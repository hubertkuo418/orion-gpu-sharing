#include "scheduler.h"
#include <algorithm>
#include <map>
#include <cstdlib>
#include <chrono>
#define MIN_DURATION 100000 // might need to change this - emperical

using namespace std;

// globals
void* klib;
vector<vector<op_info>> op_info_vector;
int* fidx;
int* num_client_kernels;
int* num_client_max_iters;
int* num_client_cur_iters;
bool* locked;

std::chrono::time_point<std::chrono::high_resolution_clock>* client_starts;
std::chrono::time_point<std::chrono::high_resolution_clock>* total_client_starts;
bool** client_starts_set;
vector<vector<float>> client_durations;

int max_sms = 132; // default (H100); overwritten at setup() from the device attribute
queue<struct func_record>** client_buffers;
pthread_mutex_t** client_mutexes;
queue<struct func_record>** buffers;
int* seen;
cudnnHandle_t* global_handle0;
cudnnHandle_t* global_handle1;

// fifo-globals
cudaStream_t sched_stream;
cudaEvent_t sched_event;

// profile-globals
cudaStream_t** sched_streams;
cudaEvent_t*** events;
int* streams;
int* event_ids;
int status;
vector<int> max_sms_clients;
vector<bool> is_train;

// ===== Improvement A: adaptive BE-duration budget (SLO-driven AIMD) =====
// Original Orion uses a static `depth` (= --orion_max_be_duration, in ns) as the cap on the
// aggregate duration of in-flight best-effort kernels. We adapt it at runtime:
//   * every ORION_ADAPT_WINDOW finished high-priority requests, compute the window's p95 latency
//   * p95 > SLO          -> budget = max(min, budget * ORION_ADAPT_MD)      (multiplicative decrease)
//   * p95 < SLO * margin -> budget = min(max, budget + ORION_ADAPT_AI)      (additive increase)
// Enabled with ORION_ADAPTIVE=1; all knobs are environment variables so the CLI stays unchanged.
static long env_long(const char* k, long d) { const char* v = getenv(k); return v ? atol(v) : d; }
static double env_double(const char* k, double d) { const char* v = getenv(k); return v ? atof(v) : d; }

struct AdaptiveBudget {
	bool enabled = false;
	double slo_ms = 0;
	double margin = 0.8;
	double md = 0.5;
	long ai = 20000;          // ns added per window
	long min_b = 1000;        // ns
	long max_b = 10000000;    // ns
	int window = 20;
	long budget = 0;
	bool ctrl_sm = false;     // also adapt the SM cap for BE ops admitted while HP runs
	int sm_thr = 0, sm_max = 0, sm_step = 4;
	vector<float> lat;
	FILE* log = NULL;
	std::chrono::time_point<std::chrono::high_resolution_clock> t0;

	FILE* hp_log = NULL;

	void init_sm(int initial_sm, int max_sm) {
		sm_thr = initial_sm; sm_max = max_sm;
		ctrl_sm = enabled && env_long("ORION_ADAPT_SM", 0) != 0;
		sm_step = (int)env_long("ORION_ADAPT_SM_STEP", 4);
		if (ctrl_sm) printf("[orion-adaptive] also controlling sm_threshold (init %d, step %d)\n", sm_thr, sm_step);
	}

	void init(long initial) {
		enabled = env_long("ORION_ADAPTIVE", 0) != 0;
		budget = initial;
		t0 = std::chrono::high_resolution_clock::now();
		const char* hl = getenv("ORION_HP_LOG");
		if (hl) { hp_log = fopen(hl, "w"); if (hp_log) fprintf(hp_log, "time_s,service_ms,budget_ns,sm_threshold\n"); }
		if (!enabled) return;
		slo_ms = env_double("ORION_SLO_MS", 20.0);
		margin = env_double("ORION_ADAPT_MARGIN", 0.8);
		md = env_double("ORION_ADAPT_MD", 0.5);
		ai = env_long("ORION_ADAPT_AI", 20000);
		min_b = env_long("ORION_ADAPT_MIN", 1000);
		max_b = env_long("ORION_ADAPT_MAX", 10000000);
		window = (int)env_long("ORION_ADAPT_WINDOW", 20);
		const char* lp = getenv("ORION_ADAPT_LOG");
		if (lp) { log = fopen(lp, "w"); if (log) fprintf(log, "time_s,window_p95_ms,budget_ns,sm_threshold\n"); }
		printf("[orion-adaptive] SLO=%.2f ms, init budget=%ld ns, window=%d, AI=%ld ns, MD=%.2f, range=[%ld,%ld]\n",
			slo_ms, budget, window, ai, md, min_b, max_b);
	}

	void on_hp_request(float ms) {
		if (hp_log) {
			double t = std::chrono::duration<double>(std::chrono::high_resolution_clock::now() - t0).count();
			fprintf(hp_log, "%.4f,%.4f,%ld,%d\n", t, ms, budget, sm_thr);
		}
		if (!enabled) return;
		lat.push_back(ms);
		if ((int)lat.size() < window) return;
		vector<float> v = lat;
		sort(v.begin(), v.end());
		float p95 = v[(v.size()*95)/100 < v.size() ? (v.size()*95)/100 : v.size()-1];
		if (p95 > slo_ms) {
			budget = max(min_b, (long)(budget * md));
			if (ctrl_sm) sm_thr = (int)(sm_thr * md);
		}
		else if (p95 < slo_ms * margin) {
			budget = min(max_b, budget + ai);
			if (ctrl_sm) sm_thr = min(sm_max, sm_thr + sm_step);
		}
		lat.clear();
		if (log) {
			double t = std::chrono::duration<double>(std::chrono::high_resolution_clock::now() - t0).count();
			fprintf(log, "%.4f,%.4f,%ld,%d\n", t, p95, budget, sm_thr);
			fflush(log);
		}
	}
};
static AdaptiveBudget adaptive;

// ===== Improvement B: lightweight, root-free profile generation ("orion-lite") =====
// ORION_GEN_PROFILE=<prefix> with kernel_file "auto": run ONE client alone, and for every op the
// interceptor captures, record (in capture order, so the profile is aligned by construction):
//   * SM need  : ceil(grid / blocksPerSM) with blocksPerSM from cudaOccupancyMaxActiveBlocksPerMultiprocessor
//                (library calls -- cuDNN / cuBLAS -- hide their launch config: assume the whole GPU)
//   * duration : cudaEvent timing around the op (solo run, ns)
//   * class    : rules on the kernel name (cudaFuncGetName) / library API type
// No Nsight Compute, no performance counters, no root.  Iteration boundaries come from the client's
// block(it) call, so num_kernels does not have to be known in advance.
struct GenOp { int type; string name; int grid; int block; size_t smem; int bpsm; int sm; int prof; float dur; };
static bool gen_mode = false;
static string gen_prefix;
static volatile int* gen_waiting = NULL;
static vector<vector<vector<GenOp>>> gen_trace; // client -> iteration -> ops
static cudaEvent_t gen_ev0, gen_ev1;
extern int max_sms;

static const char* rec_type_name(int t) {
	switch (t) {
		case KERNEL_RECORD: return "kernel";
		case CUDNN_CONV_RECORD: return "cudnnConvolutionForward";
		case CUDNN_BACKEND_RECORD: return "cudnnBackendExecute";
		case CUDNN_BNORM_RECORD: return "cudnnBatchNormForwardTraining";
		case CUDNN_BNORM_INF_RECORD: return "cudnnBatchNormForwardInference";
		case CUDNN_RNN_INF_RECORD: return "cudnnRNNForwardInference";
		case CUDNN_RNN_TRAIN_RECORD: return "cudnnRNNForwardTraining";
		case CUDNN_CONV_DATA_RECORD: return "cudnnConvolutionBackwardData";
		case CUDNN_CONV_FILTER_RECORD: return "cudnnConvolutionBackwardFilter";
		case CUDNN_BNORM_BACKWARD_RECORD: return "cudnnBatchNormBackward";
		case CUBLAS_SGEMM_RECORD: return "cublasSgemm";
		case CUBLAS_SGEMM_STRIDED_RECORD: return "cublasSgemmStridedBatched";
		case CUBLAS_MATMUL_RECORD: return "cublasLtMatmul";
		default: return "other";
	}
}

static bool name_has(const string& n, std::initializer_list<const char*> keys) {
	for (auto k : keys) if (n.find(k) != string::npos) return true;
	return false;
}

// 1 = compute-bound, 0 = memory-bound, -1 = unknown (Orion's convention)
static int classify_op(int type, const string& name) {
	switch (type) {
		case CUDNN_CONV_RECORD: case CUDNN_BACKEND_RECORD: case CUDNN_CONV_DATA_RECORD:
		case CUDNN_CONV_FILTER_RECORD: case CUBLAS_SGEMM_RECORD: case CUBLAS_SGEMM_STRIDED_RECORD:
		case CUBLAS_MATMUL_RECORD: case CUDNN_RNN_INF_RECORD: case CUDNN_RNN_TRAIN_RECORD:
			return 1;
		case CUDNN_BNORM_RECORD: case CUDNN_BNORM_INF_RECORD: case CUDNN_BNORM_BACKWARD_RECORD:
			return 0;
		default: break;
	}
	string n = name;
	for (auto& c : n) c = tolower(c);
	// depthwise convolutions are memory-bound (validated against ncu, see docs/03 B.4)
	if (name_has(n, {"depthwise"}))
		return 0;
	if (name_has(n, {"gemm", "conv", "xmma", "cutlass", "wgrad", "dgrad", "implicit", "winograd"}))
		return 1;
	if (name_has(n, {"elementwise", "vectorized", "reduce", "batch_norm", "batchnorm", "pool", "softmax",
	                 "copy", "cat_", "catarray", "index", "fill", "norm", "unrolled", "scatter", "gather",
	                 "multi_tensor", "adam", "sgd", "embedding", "nll_loss", "transpose", "upsample"}))
		return 0;
	return -1;
}

static void gen_schedule(func_record* fr, cudaStream_t* stream, int c, cudaEvent_t* ev, int* seen_, int* event_ids_, int evid, int cur_iter) {
	func_record rec = *fr;
	int before = seen_[c];
	cudaEventRecord(gen_ev0, *stream);
	schedule_kernel(rec, stream, c, ev, seen_, event_ids_, evid);
	cudaEventRecord(gen_ev1, *stream);
	cudaEventSynchronize(gen_ev1);
	if (seen_[c] == before) return; // malloc / memcpy / memset are not "ops" in Orion's profile
	float ms = 0; cudaEventElapsedTime(&ms, gen_ev0, gen_ev1);
	GenOp op;
	// cuDNN / cuBLAS calls hide their launch configs. Mark them as needing MORE than the whole GPU, so the
	// "size + sm_used <= sm_threshold" check keeps them away from an active HP request. (lite v2 used max_sms,
	// which passes the check; ncu shows 87% of ResNet50-training library ops need > 46 SMs, see docs/03 B.4.)
	op.type = rec.type; op.grid = 0; op.block = 0; op.smem = 0; op.bpsm = 0; op.sm = max_sms + 1;
	op.dur = ms * 1e6f;
	if (rec.type == KERNEL_RECORD) {
		kernel_record k = rec.data.krecord;
		const char* nm = NULL;
		if (cudaFuncGetName(&nm, k.func) == cudaSuccess && nm) op.name = nm; else op.name = "unknown_kernel";
		op.grid = k.gridDim.x * k.gridDim.y * k.gridDim.z;
		op.block = k.blockDim.x * k.blockDim.y * k.blockDim.z;
		op.smem = k.sharedMem;
		int nb = 0;
		if (cudaOccupancyMaxActiveBlocksPerMultiprocessor(&nb, k.func, op.block, k.sharedMem) != cudaSuccess || nb <= 0) nb = 1;
		cudaGetLastError();
		op.bpsm = nb;
		op.sm = (op.grid + nb - 1) / nb;
	} else {
		op.name = rec_type_name(rec.type);
	}
	for (auto& ch : op.name) if (ch == ',') ch = ';';
	op.prof = classify_op(rec.type, op.name);
	if ((int)gen_trace[c].size() <= cur_iter) gen_trace[c].resize(cur_iter + 1);
	gen_trace[c][cur_iter].push_back(op);
}

static void gen_write(int num_clients) {
	for (int c = 0; c < num_clients; c++) {
		auto& its = gen_trace[c];
		string tp = gen_prefix + "_trace.csv";
		FILE* f = fopen(tp.c_str(), "w");
		fprintf(f, "iter,idx,type,name,grid,block,smem,blocks_per_sm,sm_needed,profile,duration_ns\n");
		for (size_t it = 0; it < its.size(); it++)
			for (size_t k = 0; k < its[it].size(); k++) {
				auto& o = its[it][k];
				fprintf(f, "%zu,%zu,%s,%s,%d,%d,%zu,%d,%d,%d,%.0f\n", it, k, rec_type_name(o.type), o.name.c_str(), o.grid, o.block, o.smem, o.bpsm, o.sm, o.prof, o.dur);
			}
		fclose(f);
		// steady state = iterations >= 2 that have the most common op count; per-op median duration
		std::map<size_t, int> cnt;
		for (size_t it = 2; it < its.size(); it++) cnt[its[it].size()]++;
		size_t n = 0; int best = -1;
		for (auto& kv : cnt) if (kv.second > best) { best = kv.second; n = kv.first; }
		auto write_profile = [&](const string& path, const vector<GenOp>& ops, vector<vector<float>>* durs) {
			FILE* g = fopen(path.c_str(), "w");
			fprintf(g, "Name,Profile,Memory_footprint,SM_usage,Duration,Block,Grid\n");
			for (size_t k = 0; k < ops.size(); k++) {
				float d = ops[k].dur;
				if (durs) { auto v = (*durs)[k]; sort(v.begin(), v.end()); d = v[v.size()/2]; }
				fprintf(g, "%s,%d,0,%d,%.0f,%d,%d\n", ops[k].name.c_str(), ops[k].prof, ops[k].sm, d, ops[k].block, ops[k].grid);
			}
			fclose(g);
		};
		if (!its.empty() && !its[0].empty()) write_profile(gen_prefix + "_0", its[0], NULL);
		if (n > 0) {
			vector<vector<float>> durs(n);
			const vector<GenOp>* ref = NULL;
			for (size_t it = 2; it < its.size(); it++)
				if (its[it].size() == n) { ref = &its[it]; for (size_t k = 0; k < n; k++) durs[k].push_back(its[it][k].dur); }
			write_profile(gen_prefix + "_1", *ref, &durs);
		}
		printf("[orion-lite] client %d: iter0 ops=%zu, steady ops=%zu (%d iters). Wrote %s_{0,1,trace.csv}\n",
			c, its.empty() ? 0 : its[0].size(), n, best, gen_prefix.c_str());
	}
}

// reef
int lp_idx = 0;
int penalty = 0;
bool** request_status;
bool* stops;
bool* stop_ack;


void Scheduler::profile_reset(int num_clients) {

	for (int i=0; i<num_clients; i++) {
		seen[i] = 0;
		streams[i] = -1;
		fidx[i] = 0;
	}
}

void Scheduler::profile_prep(queue<func_record>** qbuffers, int num_clients, bool reef) {

	register_functions();
	client_buffers = (queue<struct func_record>**)malloc(num_clients * sizeof(queue<struct kernel_record>*));
	//(queue<struct kernel_record>**)qbuffers;
	for (int i=0; i<num_clients; i++)
		client_buffers[i] = (queue<struct func_record>*)(qbuffers[i]);

	int num = num_clients;

	sched_streams = (cudaStream_t**)malloc((num)*sizeof(cudaStream_t*));
	for (int i=0; i<num; i++)
		sched_streams[i] = NULL;

	events = (cudaEvent_t***)malloc((num)*sizeof(cudaEvent_t**));
	for (int i=0; i<num; i++)
		events[i] = NULL;

	create_streams(sched_streams, num, reef);
	create_events(events, num);

	for (int i=0; i<num_clients; i++)
		printf("Stream for client %d is %d\n", i, *(sched_streams[i]));

	seen = (int*)calloc(num,sizeof(int));
	event_ids = (int*)calloc(num, sizeof(int));

	streams = (int*)malloc(num_clients*sizeof(int));
	for (int i=0; i<num_clients; i++)
		streams[i] = -1;

	sched_stream = 0;

	status = -1;

}


void Scheduler::schedule_reef(vector<func_record*> frecords, int num_clients, int depth) {

	// schedule based on REEF policy

	if (num_clients==1) {
		if (frecords[0] != NULL) {
			schedule_kernel(*(frecords[0]), sched_streams[0], 0, events[0][event_ids[0]], seen, event_ids, 0);
			pop_from_queue(client_buffers[0], client_mutexes[0], 0);
		}
		return;
	}

	int hp_client = num_clients-1;
	// check for malloc operations
	for (int i=0; i<num_clients; i++) {
		if (frecords[i] != NULL) {
			if (frecords[i]->type == MALLOC_RECORD || num_client_cur_iters[i] <= 10 || num_client_cur_iters[hp_client] >= num_client_max_iters[hp_client]) {
				schedule_kernel(*(frecords[i]), sched_streams[i], i, events[i][event_ids[i]], seen, event_ids, i);
				pop_from_queue(client_buffers[i], client_mutexes[i], i);
				return;
			}
		}
	}

	// if hp is found, schedule
	if (frecords[hp_client] != NULL) {
		int hp_idx = seen[hp_client];

		schedule_kernel(*(frecords[hp_client]), sched_streams[hp_client], hp_client, events[hp_client][event_ids[hp_client]], seen, event_ids, hp_client);
		pop_from_queue(client_buffers[hp_client], client_mutexes[hp_client], hp_client);

		op_info op_info_1 = op_info_vector[hp_client][hp_idx];

		// check all kernels, and find suitable
		for (int i=0; i<hp_client; i++) {
			if (frecords[i] != NULL) {
				op_info op_info_0 = op_info_vector[i][seen[i]];
				if (op_info_0.duration <= op_info_1.duration && op_info_0.sm_used >= op_info_1.sm_used) {
					// colocate
					DEBUG_PRINT("SCHEDULE seen[0]=%d\n", seen[0]);
					schedule_kernel(*(frecords[i]), sched_streams[i], i, events[i][event_ids[i]], seen, event_ids, i);
					pop_from_queue(client_buffers[i], client_mutexes[i], i);
					// if one is found, exit
					return;
				}
			}
		}
	}
	else {
		for (int i=0; i<hp_client; i++) {
			if (frecords[i] != NULL)
				penalty += 1;
		}
		if (penalty>=depth) {
			// schedule all
			for (int i=0; i<hp_client; i++) {
				if (frecords[i] != NULL) {

					schedule_kernel(*(frecords[i]), sched_streams[i], i, events[i][event_ids[i]], seen, event_ids, i);
					pop_from_queue(client_buffers[i], client_mutexes[i], i);
				}
			}
			penalty = 0;
		}
	}
}

int Scheduler::schedule_sequential(vector<func_record*> frecords, int num_clients, int start) {

	// schedule based on temporal sharing

	// 1 client
	if (num_clients==1) {
		if (frecords[0] != NULL) {
			schedule_kernel(*(frecords[0]), sched_streams[0], 0, events[0][event_ids[0]], seen, event_ids, 0);
			pop_from_queue(client_buffers[0], client_mutexes[0], 0);
		}
		return start;
	}


	int hp_client = num_clients-1;
	// check high priority first
	if (frecords[hp_client] != NULL) {
		bool schedule = true;
		if ((num_client_cur_iters[hp_client] <= 10) || (frecords[hp_client]->type == MALLOC_RECORD))  {
			schedule = true;
		}
		else {
			// check that no other client is "active"
			for (int i=0; i<hp_client; i++) {
				if (seen[i]>0) {
					// another client is served
					schedule=false;
					break;
				}
			}
 		}
		if (schedule) {
			// schedule on stream 0
			schedule_kernel(*(frecords[hp_client]), sched_streams[0], hp_client, events[0][event_ids[0]], seen, event_ids, 0);
			pop_from_queue(client_buffers[hp_client], client_mutexes[hp_client], hp_client);
		}
	}


	int end = start + num_clients; // start+1+num_clients-1
	for (int t=start+1; t<end; t++) {
		int i = t%(num_clients-1);
		if (frecords[i] != NULL) {
			bool schedule = true;
			if (num_client_cur_iters[i] <= 10 || (frecords[i]->type == MALLOC_RECORD))
				schedule = true;
			else {
				// check non-else is running
				for (int j=0; j<num_clients; j++) {
					if (i!=j && seen[j]>0) {
						// another client is served
						schedule=false;
						break;
					}
				}
			}
			if (schedule)  {
				// schedule on stream 0
				schedule_kernel(*(frecords[i]), sched_streams[0], i, events[0][event_ids[0]], seen, event_ids, 0);
				pop_from_queue(client_buffers[i], client_mutexes[i], i);
				start = t;
				break;
			}
		}
	}

	return start;

}

void* Scheduler::busy_wait_profile(int num_clients, int iter, bool warmup, int warmup_iters, bool reef, bool seq, int depth, int hp_limit, int update_start) {


	DEBUG_PRINT("Entered busy_wait_profile! Num clients is %d\n", num_clients);
	int start0 = 0;
	int start1 = 0;

	int prev_large = -1;
	int hp_running = -1;

	bool inf_finished = false;
	bool started = false;
 	std::chrono::time_point<std::chrono::system_clock> start_time;
	auto start_total = std::chrono::high_resolution_clock::now();

	vector<bool> total_client_set(num_clients, false);
	vector<int> profiles(num_clients, -1);
	vector<int> cur_sms(num_clients, -1);
	int hp_client = num_clients-1;

	bool large_found = false;
	long sum = 0; // sum of durations of ongoing BE kernels
	long size = 0; // sum of sizes of in-the-queues BE kernels
	int start = -1;

	// BS - works only for 2 clients for now
	// TODO: check this
	int low_sms = 0;
	int high_sms = max_sms_clients[0]; // 0 is the lp client
	int sm_threshold = max_sms_clients[0]/2;
	float hp_iter_duration = 0.0; // 1 is the hp client
	float hp_limit_float = (float)hp_limit;

	if (!warmup && !reef && !seq) adaptive.init(depth);
	static bool streams_policy = env_long("ORION_POLICY_STREAMS", 0) != 0;
	long be_budget = depth;

	// if hp is inference, use max_sms + also there is no update phase
	if (!is_train[hp_client]) {
		sm_threshold = max_sms;
		update_start = INT_MAX;
		long o = env_long("ORION_SM_THRESHOLD", -1); // static override (inference HP)
		if (o >= 0) sm_threshold = (int)o;
	}
	if (!warmup && !reef && !seq) adaptive.init_sm(sm_threshold, max_sms);

	while(1) {
		vector<func_record*> frecords(num_clients, NULL);
		size = 0;

		for (int i=0; i<num_clients; i++) {
			if (seen[i] == num_client_kernels[i])
				continue;

			pthread_mutex_lock(client_mutexes[i]);
			volatile int sz = client_buffers[i]->size();
			if (sz > 0) {
				frecords[i] = &(client_buffers[i]->front());
				int cur_iter = num_client_cur_iters[i];
				if (seen[i] == 0 && client_starts_set[i][cur_iter] == false) {
					client_starts[i] = std::chrono::high_resolution_clock::now();
					client_starts_set[i][cur_iter] = true;
					if (!total_client_set[i]) {
						total_client_starts[i] = std::chrono::high_resolution_clock::now();
						total_client_set[i] = true;
					}
				}
				//if (seen[i] == num_client_kernels[i]-1)
				//	continue;
			}
			pthread_mutex_unlock(client_mutexes[i]);
		}

		if (reef) {
			schedule_reef(frecords, num_clients, depth);
		}
		else if (seq) {
			start = schedule_sequential(frecords, num_clients, start);
		}
		else {
			if (frecords[hp_client] != NULL) { // high priority

				op_info op_info_1 = op_info_vector[hp_client][seen[hp_client]];
				if (gen_mode)
					gen_schedule(frecords[hp_client], sched_streams[hp_client], hp_client, events[hp_client][event_ids[hp_client]], seen, event_ids, hp_client, num_client_cur_iters[hp_client]);
				else
				schedule_kernel(*(frecords[hp_client]), sched_streams[hp_client], hp_client, events[hp_client][event_ids[hp_client]], seen, event_ids, hp_client);
				streams[hp_client] = 1;
				profiles[hp_client] = op_info_1.profile;
				cur_sms[hp_client] = op_info_1.sm_used;

				status = 1;
				pop_from_queue(client_buffers[hp_client], client_mutexes[hp_client], hp_client);
			}
			//start = -1;
			int end = start + num_clients; // start+1+num_clients-1
			for (int t=start+1; t<end; t++) {
				// Do round-robin for the BE clients
				int j = t % (num_clients-1);
				if (frecords[j] != NULL) { // low priority
					op_info op_info_0 = op_info_vector[j][seen[j]];
					if (adaptive.ctrl_sm && !warmup && !is_train[hp_client]) sm_threshold = adaptive.sm_thr;
					bool schedule = false;

					//printf("%d, %d, %d\n", low_sms, high_sms, sm_threshold);

					if (streams_policy) // baseline: plain CUDA streams with priorities, no interference checks
						schedule = true;
					else if ((num_clients==1) || (seen[hp_client]==0) || (frecords[j]->type == MALLOC_RECORD) || (frecords[j]->type == MEMCPY_RECORD) || (frecords[j]->type == MEMSET_RECORD) || (frecords[j]->type == FREE_RECORD))
						schedule = true;
					else if (num_client_cur_iters[j] <= 10 || num_client_cur_iters[hp_client] >= num_client_max_iters[hp_client]) {
						schedule = true;
					}
					else if (seen[hp_client] >= update_start && (op_info_0.sm_used <= sm_threshold && cudaEventQuery(*(events[hp_client][update_start-1])) == cudaSuccess)) // && (op_info_0.sm_used <= 10*sm_threshold))
						schedule = true;
					else if (seen[hp_client]>0 && (size + op_info_0.sm_used <= sm_threshold) &&  ((op_info_0.profile == -1 || profiles[hp_client]==-1 || (profiles[hp_client] != op_info_0.profile))))
						schedule = true;
					if (schedule && large_found) {
						bool do_schedule = true;
						for (int k=0; k<num_clients-1; k++) {
						 	if (event_ids[k]>=1) {
								cudaError_t status = cudaEventQuery(*(events[k][event_ids[k]-1]));
								if (status != cudaSuccess) {
									do_schedule = false;
									break;
								}
							}
						}
						if (do_schedule) {
							large_found = false;
							sum = 0;
						}
						else
							schedule = false;
					}
					if (schedule) {
						//if (op_info_0.duration > depth && num_client_cur_iters[1] < num_client_max_iters[1] && seen[1]==0) {
							//block = true;
						size += op_info_0.sm_used;
						if ((frecords[j]->type != MALLOC_RECORD) && (frecords[j]->type != MEMCPY_RECORD) && (frecords[j]->type != MEMSET_RECORD) && (frecords[j]->type != FREE_RECORD))
							sum += op_info_0.duration;
						if (adaptive.enabled && !warmup) be_budget = adaptive.budget;
						if (sum > be_budget && num_client_cur_iters[hp_client] < num_client_max_iters[hp_client]) {
							large_found = true;
						}
						schedule_kernel(*(frecords[j]), sched_streams[j], j, events[j][event_ids[j]], seen, event_ids, j);
						status = 0;
						pop_from_queue(client_buffers[j], client_mutexes[j], j);

						streams[j] = 0;
						start = j;
					}
				}
			}
		}

		int finished = 0;
		for (int i=0; i<num_clients; i++) {
			//printf("Client %d, seen is %d, all is %d\n", i, seen[i], num_client_kernels[i]);
			bool already_finished = (
				(num_client_cur_iters[i] == num_client_max_iters[i])
				|| (warmup && (num_client_cur_iters[i]==warmup_iters))
				|| (stop_ack[i] == true)
			);
			if (!already_finished && gen_mode && !locked[i] && seen[i] > 0 && gen_waiting[i] == num_client_cur_iters[i]+1) {
				pthread_mutex_lock(client_mutexes[i]);
				bool empty = client_buffers[i]->empty();
				pthread_mutex_unlock(client_mutexes[i]);
				if (empty) num_client_kernels[i] = seen[i];
			}
			if (already_finished)
				finished += 1;
			else if (seen[i] == num_client_kernels[i]) {
				// check if GPU work for this client has finished
				if (!locked[i]) {
					pthread_mutex_lock(client_mutexes[i]);
					locked[i] = true;
					DEBUG_PRINT("LOCK CLIENT %d\n", i);
				}
				bool ready = true;
				if (seq) {
					if (event_ids[0] >= 1) {
						cudaError_t status = cudaEventQuery(*(events[0][event_ids[0]-1]));
						if (status != cudaSuccess)
							ready &= false;
					}
				}
				else {
					if (event_ids[i] >= 1) {
						cudaError_t status = cudaEventQuery(*(events[i][event_ids[i]-1]));
						if (status != cudaSuccess)
							ready &= false;
					}
				}
				if (ready) {
					// if yes, reset meta-structures for this client, and let it continue
					seen[i] = 0;
					if (seq)
						event_ids[0] = 0;
					event_ids[i] = 0;
					streams[i] = -1;
					fidx[i] = 0;
					request_status[i][num_client_cur_iters[i]] = true;
					pthread_mutex_unlock(client_mutexes[i]);
					DEBUG_PRINT("UNLOCK CLIENT %d\n", i);
					num_client_cur_iters[i] += 1;
					locked[i] = false;
					if (gen_mode) num_client_kernels[i] = 1 << 29; // boundary re-detected every iteration

					auto end = std::chrono::high_resolution_clock::now();
					float duration = std::chrono::duration_cast<std::chrono::microseconds>(end - client_starts[i]).count();
					duration /= 1000.0;
					client_durations[i].push_back(duration);
					if (!warmup && !reef && !seq && i==hp_client && !is_train[hp_client])
						adaptive.on_hp_request(duration);
					if (!reef && !seq && i==hp_client && is_train[hp_client]) {
						printf("Client %d finished iteration %d, it took %f ms\n", i, num_client_cur_iters[i], duration);
						hp_iter_duration += duration;
						if ((num_client_cur_iters[i] % 10) == 0 && low_sms != sm_threshold) {
							float hp_avg_duration = hp_iter_duration/10.0;
							printf("--------------------- Average iter duration for client 1 is %f ms, limit is %f ms, sm_threshold is %d\n", hp_avg_duration, hp_limit_float, sm_threshold);
							hp_iter_duration = 0;

							// TODO: add better stopping conditions
							if (hp_avg_duration > hp_limit_float) {
								high_sms = sm_threshold;
								sm_threshold = (low_sms+high_sms)/2;
							}
							else {
								low_sms = sm_threshold;
								sm_threshold = (low_sms+high_sms)/2;
							}
						}
					}
					//printf("Client %d finished iteration %d, it took %f ms, seen is %d\n", i, num_client_cur_iters[i], duration, seen[i]);
				}
				if (
					(num_client_cur_iters[i] == num_client_max_iters[i])
					|| (warmup && (num_client_cur_iters[i]==warmup_iters))
					|| (stop_ack[i] == true)
				) {
					finished += 1;
					if (!warmup) {
						auto end_total = std::chrono::high_resolution_clock::now();
						float duration = std::chrono::duration_cast<std::chrono::milliseconds>(end_total - total_client_starts[i]).count();
						duration /= 1000.0;
						printf("Client %d, Total loop took %f sec\n", i, duration);
						if (i==num_clients-1) {
							for (int k=0; k<num_clients-1; k++) {
								printf("======= Client %d has done %d iterations\n", k, num_client_cur_iters[k]);
								if (!locked[k])
									pthread_mutex_lock(client_mutexes[k]);
								stops[k] = true;
								if (!locked[k])
									pthread_mutex_unlock(client_mutexes[k]);
							}
						}
					}
				}
			}
		}

		if (finished==num_clients) {
			printf("EXIT LOOP!\n");
			break;
		}

	}
	if (!warmup) {
		auto end_total = std::chrono::high_resolution_clock::now();
		float duration = std::chrono::duration_cast<std::chrono::milliseconds>(end_total - start_total).count();
		duration /= 1000.0;
		printf("Total loop took %f sec\n", duration);
		if (gen_mode) gen_write(num_clients);
		if (adaptive.hp_log) fflush(adaptive.hp_log);
		//process_eval(client_durations);
	}

	return NULL;
}

extern "C" {

	Scheduler* sched_init() {

		Scheduler* sched = new Scheduler();
		return sched;
	}


	void populate_kernel_info(char* kernel_info_file, vector<op_info> &ops) {

		// TODO: make this more generic, e.g. pass files/models w.r.t input
		printf("KERNEL_INFO_FILE IS %s\n", kernel_info_file);
		if (strcmp(kernel_info_file, "auto") == 0) {
			// placeholder profile for ORION_GEN_PROFILE runs: unknown profile, whole GPU, 0 duration
			for (int k = 0; k < 200000; k++) ops.push_back({"auto", -1, 0, max_sms, 0.0f});
			return;
		}
		string line;
		std::ifstream infile(kernel_info_file);
		assert (infile.is_open());

		// ignore header
		std::getline(infile, line);

		while (std::getline(infile, line))
		{

			vector<string> v;
			stringstream sline = stringstream(line);
			while (sline.good()) {
        		string substr;
        		getline(sline, substr, ',');
        		v.push_back(substr);
    		}

			op_info info = {v[0], stoi(v[1]), stoi(v[2]), stoi(v[3]), stof(v[4])};

			ops.push_back(info);
		}

		infile.close();

	}

	void setup_change(Scheduler* scheduler, int client_id, char* file, int num_kernels) {

		// needed for backward

		op_info_vector[client_id].clear();
		populate_kernel_info(file, op_info_vector[client_id]);
		int max_sm_used = 0;
		for (auto info: op_info_vector[client_id])
			max_sm_used = max(max_sm_used, info.sm_used);
		max_sms_clients[client_id] = max_sm_used;
		num_client_kernels[client_id] = num_kernels;

	}

	void setup(
		Scheduler* scheduler,
		int num_clients,
		int* tids,
		char** models,
		char** files,
		int* num_kernels,
		int* num_iters,
		bool* train,
		bool reef,
		bool sequential
	) {

		struct passwd *pw = getpwuid(getuid());
		char *homedir = pw->pw_dir;
		char* lib_path = "/orion/src/cuda_capture/libinttemp.so";

		klib = dlopen(strcat(homedir, lib_path), RTLD_NOW | RTLD_GLOBAL);

		if (!klib) {
			fprintf(stderr, "Error: %s\n", dlerror());
			return;
		}

#ifdef SYS_gettid
		pid_t mytid = syscall(SYS_gettid);
#else
#error "SYS_gettid unavailable on this system"
#endif

		// 1. thread structures
		pid_t** thread_ids_all = (pid_t**)dlsym(klib, "thread_ids");
		*thread_ids_all = (pid_t*)malloc((2*num_clients+1)*sizeof(pid_t)); // 2*N threads + scheduler

		for (int i=0; i<num_clients; i++)
			(*thread_ids_all)[i] = tids[i];
		(*thread_ids_all)[num_clients] = mytid;
		for (int i=num_clients+1; i<2*num_clients+1; i++)
			(*thread_ids_all)[i] = 0;
		//printf("address is %p, %p\n", thread_ids_all, *thread_ids_all);

		int** num_total_clients = (int**)dlsym(klib, "num_total_clients");
		*num_total_clients = (int*)malloc(sizeof(int));
		**num_total_clients = num_clients;

		for (int i=0; i<=num_clients; i++) {
			DEBUG_PRINT("Scheduler setup the thread id at %d to be %d\n", i, (*thread_ids_all)[i]);
		}

		// query the real number of SMs (RTX 4070 = 46) instead of the hard-coded H100 value
		{
			int dev = 0, sms = 0;
			cudaGetDevice(&dev);
			if (cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev) == cudaSuccess && sms > 0)
				max_sms = sms;
			printf("[orion] max_sms = %d\n", max_sms);
		}

		const char* gp = getenv("ORION_GEN_PROFILE");
		if (gp) {
			gen_mode = true;
			gen_prefix = gp;
			gen_trace.resize(num_clients);
			cudaEventCreate(&gen_ev0);
			cudaEventCreate(&gen_ev1);
			volatile int** wp = (volatile int**)dlsym(klib, "client_waiting_iter");
			assert(wp != NULL);
			*wp = (volatile int*)calloc(num_clients, sizeof(int));
			gen_waiting = *wp;
			printf("[orion-lite] profile generation mode, output prefix %s\n", gp);
		}

		// 2. metadata structures
		for (int i=0; i<num_clients; i++) {
			op_info_vector.push_back({});
			client_durations.push_back({});
			populate_kernel_info(files[i], op_info_vector[i]);
			int max_sm_used = 0;
			for (auto info: op_info_vector[i])
				max_sm_used = max(max_sm_used, info.sm_used);
			max_sms_clients.push_back(max_sm_used);
			printf("----------- SIZE: %d\n", op_info_vector[i].size());
			is_train.push_back(train[i]);
		}

		// 3. indexes
		int** fidx_ptr = (int**)dlsym(klib, "func_indexes");
		*fidx_ptr = (int*)calloc(num_clients, sizeof(int));
		fidx = *fidx_ptr;

		num_client_kernels = num_kernels;
		num_client_max_iters = num_iters;

		num_client_cur_iters = (int*)calloc(num_clients, sizeof(int));
		locked = (bool*)calloc(num_clients, sizeof(bool));

		// to get measurements
		client_starts = (std::chrono::time_point<std::chrono::high_resolution_clock>*)calloc(num_clients, sizeof(std::chrono::time_point<std::chrono::high_resolution_clock>));
		total_client_starts = (std::chrono::time_point<std::chrono::high_resolution_clock>*)calloc(num_clients, sizeof(std::chrono::time_point<std::chrono::high_resolution_clock>));
		client_starts_set = (bool**)malloc(num_clients*sizeof(bool*));
		for (int i=0; i<num_clients; i++) {
			client_starts_set[i] = (bool*)calloc(num_client_max_iters[i], sizeof(bool));
		}

		// 4. communication queues + locks
		queue<func_record>*** buffers_ptr = (queue<func_record>***)dlsym(klib, "kqueues");
		*buffers_ptr = (queue<func_record>**)malloc(num_clients*sizeof(queue<func_record>*));
		queue<func_record>** buffers = *buffers_ptr;
		for (int i=0; i<num_clients; i++) {
			buffers[i] = new queue<func_record>();
			printf("size is %d\n", buffers[i]->size());
		}

		pthread_mutex_t*** client_mutexes_ptr = (pthread_mutex_t***)dlsym(klib, "mutexes");
		*client_mutexes_ptr = (pthread_mutex_t**)malloc(num_clients*sizeof(pthread_mutex_t*));
		client_mutexes = *client_mutexes_ptr;
		for (int i=0; i<num_clients; i++) {
			client_mutexes[i] = new pthread_mutex_t(); //(pthread_mutex_t*)malloc(sizeof(pthread_mutex_t));
		}
		scheduler->profile_prep(buffers, num_clients, reef);

		// 5. runtime control
		bool*** request_status_ptr = (bool***)dlsym(klib, "client_request_status");
		*request_status_ptr = (bool**)malloc(num_clients*sizeof(bool*));
		request_status = *request_status_ptr;

		bool* is_sequential = (bool*)dlsym(klib, "is_sequential");
		*is_sequential = sequential;

		cudaStream_t*** client_sched_streams_ptr = (cudaStream_t***)dlsym(klib, "client_streams");
		*client_sched_streams_ptr = sched_streams;

		// check!
		bool** stops_ptr = (bool**)dlsym(klib, "client_stop");
		*stops_ptr = (bool*)calloc(num_clients, sizeof(bool));
		stops = *stops_ptr;

		bool** stop_ack_ptr = (bool**)dlsym(klib, "client_stop_ack");
		*stop_ack_ptr = (bool*)calloc(num_clients, sizeof(bool));
		stop_ack = *stop_ack_ptr;

		bool** affinity_set_ptr = (bool**)dlsym(klib, "affinity_set");
		(*affinity_set_ptr) = (bool*)calloc(num_clients+1, sizeof(bool));

		for (int i=0; i<num_clients; i++) {
			request_status[i] = (bool*)calloc(num_client_max_iters[i], sizeof(bool));
		}

	}


	void* schedule(Scheduler* scheduler, int num_clients, bool profile_mode, int iter, bool warmup, int warmup_iters, bool reef, bool seq, int reef_depth, int hp_limit, int update_start) {

		DEBUG_PRINT("entered sched func!\n");
		if (profile_mode)
			scheduler->busy_wait_profile(num_clients, iter, warmup, warmup_iters, reef, seq, reef_depth, hp_limit, update_start);
		DEBUG_PRINT("exited sched func!\n");
		return NULL;
	}

	void* reset(Scheduler* scheduler, int num_clients) {
		scheduler->profile_reset(num_clients);
		return NULL;
	}
}