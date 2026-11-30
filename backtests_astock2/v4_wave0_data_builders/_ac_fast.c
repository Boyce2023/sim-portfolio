/*
 * Fast UTF-8 byte-level Aho-Corasick multi-pattern matcher for W0-3.
 * Supports optional ASCII alphanumeric word-boundary checks per pattern.
 * Zero dynamic allocations per scan call; deterministic and thread/process-safe.
 */
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

typedef struct {
    int32_t next[256];
    int32_t fail;
    int32_t out_head; /* index into outputs array, -1 if none */
} ACNode;

typedef struct {
    int32_t pat_id;
    int32_t pat_len;
    uint8_t ascii_bound;
    int32_t next_out;
} ACOut;

typedef struct {
    ACNode *nodes;
    int32_t n_nodes;
    int32_t cap_nodes;
    ACOut *outs;
    int32_t n_outs;
    int32_t cap_outs;
    int32_t *seen_stamp;
    int32_t n_pats;
    int32_t cur_stamp;
} ACMatcher;

static inline int is_alnum_ascii(unsigned char c) {
    return (c >= '0' && c <= '9') || (c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z');
}

static int32_t new_node(ACMatcher *m) {
    if (m->n_nodes >= m->cap_nodes) {
        int32_t ncap = m->cap_nodes * 2;
        ACNode *p = (ACNode *)realloc(m->nodes, (size_t)ncap * sizeof(ACNode));
        if (!p) return -1;
        m->nodes = p;
        m->cap_nodes = ncap;
    }
    int32_t idx = m->n_nodes++;
    memset(m->nodes[idx].next, -1, sizeof(m->nodes[idx].next));
    m->nodes[idx].fail = 0;
    m->nodes[idx].out_head = -1;
    return idx;
}

static int32_t add_out(ACMatcher *m, int32_t pat_id, int32_t pat_len, uint8_t ascii_bound, int32_t prev_head) {
    if (m->n_outs >= m->cap_outs) {
        int32_t ncap = m->cap_outs * 2;
        ACOut *p = (ACOut *)realloc(m->outs, (size_t)ncap * sizeof(ACOut));
        if (!p) return -1;
        m->outs = p;
        m->cap_outs = ncap;
    }
    int32_t idx = m->n_outs++;
    m->outs[idx].pat_id = pat_id;
    m->outs[idx].pat_len = pat_len;
    m->outs[idx].ascii_bound = ascii_bound;
    m->outs[idx].next_out = prev_head;
    return idx;
}

ACMatcher *ac_create(int32_t max_pats) {
    ACMatcher *m = (ACMatcher *)calloc(1, sizeof(ACMatcher));
    if (!m) return NULL;
    m->cap_nodes = 8192;
    m->nodes = (ACNode *)malloc((size_t)m->cap_nodes * sizeof(ACNode));
    m->cap_outs = 4096;
    m->outs = (ACOut *)malloc((size_t)m->cap_outs * sizeof(ACOut));
    m->n_pats = max_pats > 0 ? max_pats : 1;
    m->seen_stamp = (int32_t *)calloc((size_t)m->n_pats, sizeof(int32_t));
    m->cur_stamp = 1;
    if (!m->nodes || !m->outs || !m->seen_stamp) {
        free(m->nodes); free(m->outs); free(m->seen_stamp); free(m);
        return NULL;
    }
    new_node(m); /* root = 0 */
    return m;
}

int32_t ac_add_pattern(ACMatcher *m, const char *pat, int32_t pat_len, int32_t pat_id, int32_t ascii_bound) {
    if (!m || !pat || pat_len <= 0 || pat_id < 0 || pat_id >= m->n_pats) return -1;
    int32_t cur = 0;
    const unsigned char *u = (const unsigned char *)pat;
    for (int32_t i = 0; i < pat_len; i++) {
        unsigned char c = u[i];
        int32_t nxt = m->nodes[cur].next[c];
        if (nxt < 0) {
            nxt = new_node(m);
            if (nxt < 0) return -1;
            m->nodes[cur].next[c] = nxt;
        }
        cur = nxt;
    }
    int32_t oh = add_out(m, pat_id, pat_len, (uint8_t)(ascii_bound ? 1 : 0), m->nodes[cur].out_head);
    if (oh < 0) return -1;
    m->nodes[cur].out_head = oh;
    return 0;
}

int32_t ac_build(ACMatcher *m) {
    if (!m) return -1;
    int32_t *q = (int32_t *)malloc((size_t)m->n_nodes * sizeof(int32_t));
    if (!q) return -1;
    int32_t head = 0, tail = 0;
    for (int c = 0; c < 256; c++) {
        int32_t nxt = m->nodes[0].next[c];
        if (nxt >= 0) {
            m->nodes[nxt].fail = 0;
            q[tail++] = nxt;
        } else {
            m->nodes[0].next[c] = 0;
        }
    }
    while (head < tail) {
        int32_t u = q[head++];
        int32_t f = m->nodes[u].fail;
        /* Append fail outputs cleanly without duplicating nodes */
        if (m->nodes[f].out_head >= 0) {
            int32_t tail_out = m->nodes[u].out_head;
            if (tail_out < 0) {
                m->nodes[u].out_head = m->nodes[f].out_head;
            } else {
                int32_t cur_o = m->nodes[f].out_head;
                while (cur_o >= 0) {
                    ACOut o = m->outs[cur_o];
                    int32_t no = add_out(m, o.pat_id, o.pat_len, o.ascii_bound, m->nodes[u].out_head);
                    if (no < 0) { free(q); return -1; }
                    m->nodes[u].out_head = no;
                    cur_o = o.next_out;
                }
            }
        }
        for (int c = 0; c < 256; c++) {
            int32_t v = m->nodes[u].next[c];
            if (v >= 0) {
                m->nodes[v].fail = m->nodes[f].next[c];
                q[tail++] = v;
            } else {
                m->nodes[u].next[c] = m->nodes[f].next[c];
            }
        }
    }
    free(q);
    return 0;
}

int32_t ac_scan_unique(ACMatcher *m, const char *text, int32_t text_len, int32_t *out_ids, int32_t max_out) {
    if (!m || !text || text_len <= 0 || !out_ids || max_out <= 0) return 0;
    m->cur_stamp++;
    if (m->cur_stamp >= 2000000000) {
        memset(m->seen_stamp, 0, (size_t)m->n_pats * sizeof(int32_t));
        m->cur_stamp = 1;
    }
    int32_t stamp = m->cur_stamp;
    int32_t state = 0;
    int32_t cnt = 0;
    const unsigned char *u = (const unsigned char *)text;
    for (int32_t i = 0; i < text_len; i++) {
        state = m->nodes[state].next[u[i]];
        int32_t oh = m->nodes[state].out_head;
        while (oh >= 0) {
            ACOut o = m->outs[oh];
            int32_t pid = o.pat_id;
            if (m->seen_stamp[pid] != stamp) {
                int ok = 1;
                if (o.ascii_bound) {
                    int32_t start = i - o.pat_len + 1;
                    if (start > 0 && is_alnum_ascii(u[start - 1])) ok = 0;
                    if (ok && (i + 1 < text_len) && is_alnum_ascii(u[i + 1])) ok = 0;
                }
                if (ok) {
                    m->seen_stamp[pid] = stamp;
                    if (cnt < max_out) {
                        out_ids[cnt++] = pid;
                    }
                }
            }
            oh = o.next_out;
        }
    }
    return cnt;
}

void ac_free(ACMatcher *m) {
    if (!m) return;
    free(m->nodes);
    free(m->outs);
    free(m->seen_stamp);
    free(m);
}
