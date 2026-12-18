// Self-play data generator: MCTS teacher for N x N, K in a row.
// compile: gcc -O3 -fopenmp mcts.c -lm -o mcts
// usage:   mcts N K playouts positions seed out.bin [dirichlet_eps]
#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <string.h>
#include <stdint.h>

#ifdef _OPENMP
#include <omp.h>
#endif

static int N, K, C, NL;
static int *lines = NULL; // [NL * K]

static inline uint32_t xorshift32(uint64_t *state) {
  uint64_t x = *state;
  x ^= x << 13;
  x ^= x >> 7;
  x ^= x << 17;
  *state = x;
  return (uint32_t)(x >> 11);
}

static inline double rndf(uint64_t *state) {
  return (xorshift32(state) & 0xFFFFFFu) / 16777216.0;
}

static void build_lines(void) {
  int dr[4] = {0, 1, 1, 1}, dc[4] = {1, 0, 1, -1};
  int cap = 4 * N * N + 16;
  lines = (int *)malloc((size_t)cap * (size_t)K * sizeof(int));
  if (!lines) { fprintf(stderr, "malloc lines failed\n"); exit(1); }

  NL = 0;
  for (int r = 0; r < N; r++) {
    for (int c = 0; c < N; c++) {
      for (int d = 0; d < 4; d++) {
        int er = r + dr[d] * (K - 1);
        int ec = c + dc[d] * (K - 1);
        if (er < 0 || er >= N || ec < 0 || ec >= N) continue;
        if (NL >= cap) {
          cap *= 2;
          lines = (int *)realloc(lines, (size_t)cap * (size_t)K * sizeof(int));
          if (!lines) { fprintf(stderr, "realloc lines failed\n"); exit(1); }
        }
        for (int k = 0; k < K; k++) {
          lines[NL * K + k] = (r + dr[d] * k) * N + (c + dc[d] * k);
        }
        NL++;
      }
    }
  }
}

static int winner(const int8_t *b) {
  for (int l = 0; l < NL; l++) {
    const int *ln = &lines[l * K];
    int p = b[ln[0]];
    if (!p) continue;
    int k = 1;
    while (k < K && b[ln[k]] == p) k++;
    if (k == K) return p;
  }
  return 0;
}

static int win_move(const int8_t *b, int p) {
  for (int l = 0; l < NL; l++) {
    const int *ln = &lines[l * K];
    int mine = 0, empty = -1, bad = 0;
    for (int k = 0; k < K; k++) {
      int idx = ln[k];
      int v = b[idx];
      if (v == p) mine++;
      else if (v == 0) empty = idx;
      else { bad = 1; break; }
    }
    if (!bad && mine == K - 1 && empty >= 0) return empty;
  }
  return -1;
}

static int full(const int8_t *b) {
  for (int i = 0; i < C; i++) if (!b[i]) return 0;
  return 1;
}

static int rollout(int8_t *b, int turn, int *empty_buf, uint64_t *rng) {
  for (;;) {
    int w = winner(b);
    if (w) return w;
    if (full(b)) return 0;

    int m = win_move(b, turn);
    if (m < 0) m = win_move(b, 3 - turn);
    if (m < 0) {
      int n = 0;
      for (int i = 0; i < C; i++) if (!b[i]) empty_buf[n++] = i;
      m = empty_buf[xorshift32(rng) % (uint32_t)n];
    }
    b[m] = (int8_t)turn;
    turn = 3 - turn;
  }
}

typedef struct {
  int parent, move, player;
  int visits;
  double wins;
  int *child;
  int *untried;
  int nun;
} Node;

typedef struct {
  Node *pool;
  int cap;
  int8_t *board_buf;
  int *empty_buf;
} MctsWorkspace;

static MctsWorkspace *ws_create(int playouts) {
  MctsWorkspace *ws = (MctsWorkspace *)calloc(1, sizeof(MctsWorkspace));
  ws->cap = playouts + 4;
  ws->pool = (Node *)calloc((size_t)ws->cap, sizeof(Node));
  for (int i = 0; i < ws->cap; i++) {
    ws->pool[i].child = (int *)malloc((size_t)C * sizeof(int));
    ws->pool[i].untried = (int *)malloc((size_t)C * sizeof(int));
  }
  ws->board_buf = (int8_t *)malloc((size_t)C);
  ws->empty_buf = (int *)malloc((size_t)C * sizeof(int));
  return ws;
}

static void ws_free(MctsWorkspace *ws) {
  if (!ws) return;
  for (int i = 0; i < ws->cap; i++) {
    free(ws->pool[i].child);
    free(ws->pool[i].untried);
  }
  free(ws->pool);
  free(ws->board_buf);
  free(ws->empty_buf);
  free(ws);
}

static int new_node(MctsWorkspace *ws, int *cnt, int parent, int move, int player, const int8_t *b) {
  int id = (*cnt)++;
  Node *n = &ws->pool[id];
  n->parent = parent;
  n->move = move;
  n->player = player;
  n->visits = 0;
  n->wins = 0.0;
  n->nun = 0;
  for (int i = 0; i < C; i++) {
    n->child[i] = -1;
    if (!b[i]) n->untried[n->nun++] = i;
  }
  return id;
}

static void mcts_search(MctsWorkspace *ws, const int8_t *root_b, int turn, int playouts,
                        double dir_eps, double *vis, uint64_t *rng) {
  int cnt = 0;
  int root = new_node(ws, &cnt, -1, -1, 3 - turn, root_b);
  int8_t *b = ws->board_buf;

  for (int it = 0; it < playouts; it++) {
    memcpy(b, root_b, (size_t)C);
    int cur = root, t = turn, w = 0;

    for (;;) {
      w = winner(b);
      if (w || full(b)) break;
      Node *n = &ws->pool[cur];

      if (n->nun > 0) {
        int k = (int)(xorshift32(rng) % (uint32_t)n->nun);
        int m = n->untried[k];
        n->untried[k] = n->untried[--n->nun];
        b[m] = (int8_t)t;
        int ch = new_node(ws, &cnt, cur, m, t, b);
        n->child[m] = ch;
        cur = ch;
        t = 3 - t;
        w = winner(b);
        if (!w && !full(b)) w = rollout(b, t, ws->empty_buf, rng);
        break;
      }

      double best = -1e18;
      int bc = -1;
      double lp = log((double)n->visits + 1.0);
      for (int i = 0; i < C; i++) {
        int ch = n->child[i];
        if (ch < 0) continue;
        Node *c = &ws->pool[ch];
        double prior = 0.0;
        if (cur == root && dir_eps > 0.0) {
          double noise = -log(fmax(rndf(rng), 1e-12)); // Gamma(1,1) ~ Exp(1)
          prior = dir_eps * noise / sqrt((double)c->visits + 1.0);
        }
        double score = (c->wins / (double)c->visits) + 1.4 * sqrt(lp / (double)c->visits) + prior;
        if (score > best) { best = score; bc = ch; }
      }
      if (bc < 0) break;
      cur = bc;
      b[ws->pool[cur].move] = (int8_t)t;
      t = 3 - t;
    }

    for (int x = cur; x >= 0; x = ws->pool[x].parent) {
      ws->pool[x].visits++;
      if (w == 0) ws->pool[x].wins += 0.5;
      else if (w == ws->pool[x].player) ws->pool[x].wins += 1.0;
    }
  }

  for (int i = 0; i < C; i++) {
    int ch = ws->pool[root].child[i];
    vis[i] = (ch >= 0) ? (double)ws->pool[ch].visits : 0.0;
  }
}

int main(int argc, char **argv) {
  if (argc < 7) {
    fprintf(stderr, "usage: %s N K playouts positions seed out.bin [dir_eps]\n", argv[0]);
    return 1;
  }
  N = atoi(argv[1]);
  K = atoi(argv[2]);
  int P = atoi(argv[3]);
  long want = atol(argv[4]);
  uint64_t base_seed = strtoull(argv[5], NULL, 10) * 2654435761ULL + 88172645463325252ULL;
  double dir_eps = (argc >= 8) ? atof(argv[7]) : 0.0;

  if (N < 3 || K < 3 || K > N || P < 1 || want < 1) {
    fprintf(stderr, "invalid parameters\n");
    return 1;
  }

  C = N * N;
  build_lines();

  FILE *out = fopen(argv[6], "ab");
  if (!out) { perror("fopen"); return 1; }

  int nthreads = 1;
#ifdef _OPENMP
  #pragma omp parallel
  {
    #pragma omp single
    nthreads = omp_get_num_threads();
  }
#endif

  MctsWorkspace **wss = (MctsWorkspace **)malloc((size_t)nthreads * sizeof(MctsWorkspace *));
  for (int t = 0; t < nthreads; t++) wss[t] = ws_create(P);

  long made = 0;
  int8_t *rel = (int8_t *)malloc((size_t)C);
  float *pol = (float *)malloc((size_t)C * sizeof(float));
  double *vis = (double *)malloc((size_t)C * sizeof(double));

  while (made < want) {
    int8_t *b = (int8_t *)calloc((size_t)C, 1);
    int turn = 1, ply = 0;
    uint64_t game_rng = base_seed ^ (uint64_t)(made + 1) * 1469598103934665603ULL;

    while (!winner(b) && !full(b) && made < want) {
      int tid = 0;
#ifdef _OPENMP
      tid = omp_get_thread_num();
#endif
      mcts_search(wss[tid], b, turn, P, dir_eps, vis, &game_rng);

      double tot = 0.0;
      for (int i = 0; i < C; i++) tot += vis[i];
      if (tot <= 0.0) break;

      for (int i = 0; i < C; i++) {
        rel[i] = !b[i] ? 0 : (b[i] == turn ? 1 : 2);
        pol[i] = (float)(vis[i] / tot);
      }

      #pragma omp critical
      if (made < want) {
        fwrite(rel, 1, (size_t)C, out);
        fwrite(pol, sizeof(float), (size_t)C, out);
        made++;
      }

      int m = -1;
      if (rndf(&game_rng) < 0.12) {
        int n = 0;
        for (int i = 0; i < C; i++) if (!b[i]) wss[tid]->empty_buf[n++] = i;
        m = wss[tid]->empty_buf[xorshift32(&game_rng) % (uint32_t)n];
      } else if (ply < 6) {
        double r = rndf(&game_rng) * tot, acc = 0.0;
        for (int i = 0; i < C; i++) {
          acc += vis[i];
          if (vis[i] > 0.0 && r <= acc) { m = i; break; }
        }
        if (m < 0) m = 0;
      } else {
        double bv = -1.0;
        for (int i = 0; i < C; i++) if (vis[i] > bv) { bv = vis[i]; m = i; }
      }
      if (b[m] != 0) {
        for (int i = 0; i < C; i++) if (!b[i]) { m = i; break; }
      }
      b[m] = (int8_t)turn;
      turn = 3 - turn;
      ply++;
    }
    free(b);
  }

  fclose(out);
  for (int t = 0; t < nthreads; t++) ws_free(wss[t]);
  free(wss);
  free(rel);
  free(pol);
  free(vis);
  free(lines);
  return 0;
}