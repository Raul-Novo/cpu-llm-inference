#include <math.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#ifdef _WIN32
#include <windows.h>
#else
#include <pthread.h>
#include <unistd.h>
#endif

#define GGUF_VERSION 3
#define GGUF_DEFAULT_ALIGNMENT 32
#define MAX_DIMS 4
#define MAX_NAME 160
#define MAX_KEY 256

enum {
  GGUF_TYPE_UINT8 = 0,
  GGUF_TYPE_INT8 = 1,
  GGUF_TYPE_UINT16 = 2,
  GGUF_TYPE_INT16 = 3,
  GGUF_TYPE_UINT32 = 4,
  GGUF_TYPE_INT32 = 5,
  GGUF_TYPE_FLOAT32 = 6,
  GGUF_TYPE_BOOL = 7,
  GGUF_TYPE_STRING = 8,
  GGUF_TYPE_ARRAY = 9,
  GGUF_TYPE_UINT64 = 10,
  GGUF_TYPE_INT64 = 11,
  GGUF_TYPE_FLOAT64 = 12
};

enum {
  GGML_TYPE_F32 = 0,
  GGML_TYPE_F16 = 1,
  GGML_TYPE_Q4_0 = 2,
  GGML_TYPE_Q8_0 = 8
};

typedef struct {
  char name[MAX_NAME];
  uint32_t n_dims;
  uint64_t ne[MAX_DIMS];
  uint32_t type;
  uint64_t offset;
  size_t size;
  void* data;
} Tensor;

typedef struct {
  int vocab_size;
  char** tokens;
  float* scores;
  int bos_id;
  int eos_id;
  int unk_id;
  bool add_bos;
} Tokenizer;

typedef struct {
  int dim;
  int hidden_dim;
  int n_layers;
  int n_heads;
  int n_kv_heads;
  int head_dim;
  int rope_dim;
  int vocab_size;
  int model_context;
  float rms_eps;
  float rope_freq_base;
} Config;

typedef struct {
  Tensor* token_embd;
  Tensor* output_norm;
  Tensor* output;

  Tensor** attn_norm;
  Tensor** wq;
  Tensor** wk;
  Tensor** wv;
  Tensor** wo;

  Tensor** ffn_norm;
  Tensor** w_gate;
  Tensor** w_up;
  Tensor** w_down;
} Weights;

typedef struct {
  Config config;
  Tokenizer tok;

  Tensor* tensors;
  int tensor_count;
  int tensor_cap;

  Weights w;
  int alignment;
  size_t loaded_bytes;
} Model;

typedef struct {
  float* x;
  float* xb;
  float* xb2;
  float* q;
  float* k;
  float* v;
  float* att;
  float* gate;
  float* up;
  float* hidden;
  float* logits;
  float* key_cache;
  float* value_cache;
  int context;
} State;

typedef struct {
  uint32_t type;
  uint64_t len;
  void* data;
} TempArray;

typedef struct {
  const Tensor* t;
  const float* x;
  float* y;
  int row_begin;
  int row_end;
} MatvecJob;

typedef struct {
  int id;
  float p;
} Candidate;

static int g_threads = 1;

static void die(const char* msg) {
  fprintf(stderr, "error: %s\n", msg);
  exit(1);
}

static void* xmalloc(size_t n) {
  void* p = malloc(n ? n : 1);
  if (!p)
    die("out of memory");
  return p;
}

static void* xcalloc(size_t n, size_t s) {
  void* p = calloc(n ? n : 1, s ? s : 1);
  if (!p)
    die("out of memory");
  return p;
}

static uint16_t read_u16(FILE* f) {
  uint16_t x;
  if (fread(&x, sizeof(x), 1, f) != 1)
    die("unexpected end of file");
  return x;
}

static uint32_t read_u32(FILE* f) {
  uint32_t x;
  if (fread(&x, sizeof(x), 1, f) != 1)
    die("unexpected end of file");
  return x;
}

static int32_t read_i32(FILE* f) {
  int32_t x;
  if (fread(&x, sizeof(x), 1, f) != 1)
    die("unexpected end of file");
  return x;
}

static uint64_t read_u64(FILE* f) {
  uint64_t x;
  if (fread(&x, sizeof(x), 1, f) != 1)
    die("unexpected end of file");
  return x;
}

static int64_t read_i64(FILE* f) {
  int64_t x;
  if (fread(&x, sizeof(x), 1, f) != 1)
    die("unexpected end of file");
  return x;
}

static float read_f32(FILE* f) {
  float x;
  if (fread(&x, sizeof(x), 1, f) != 1)
    die("unexpected end of file");
  return x;
}

static double read_f64(FILE* f) {
  double x;
  if (fread(&x, sizeof(x), 1, f) != 1)
    die("unexpected end of file");
  return x;
}

static char* read_string(FILE* f) {
  uint64_t len = read_u64(f);
  if (len > 1024ull * 1024ull * 1024ull)
    die("GGUF string is too large");

  char* s = (char*)xmalloc((size_t)len + 1);
  if (len && fread(s, 1, (size_t)len, f) != len)
    die("unexpected end of file");

  s[len] = 0;
  return s;
}

static long long tell64(FILE* f) {
#ifdef _WIN32
  return _ftelli64(f);
#else
  return (long long)ftello(f);
#endif
}

static int seek64(FILE* f, long long offset, int origin) {
#ifdef _WIN32
  return _fseeki64(f, offset, origin);
#else
  return fseeko(f, (off_t)offset, origin);
#endif
}

static size_t ggml_tensor_bytes(uint32_t type, const uint64_t* ne, uint32_t n_dims) {
  uint64_t n = 1;
  for (uint32_t i = 0; i < n_dims; i++)
    n *= ne[i];

  if (type == GGML_TYPE_F32)
    return (size_t)n * 4;

  if (type == GGML_TYPE_F16)
    return (size_t)n * 2;

  if (type == GGML_TYPE_Q4_0) {
    if (n % 32 != 0)
      die("Q4_0 tensor element count is not divisible by 32");
    return (size_t)(n / 32) * 18;
  }

  if (type == GGML_TYPE_Q8_0) {
    if (n % 32 != 0)
      die("Q8_0 tensor element count is not divisible by 32");
    return (size_t)(n / 32) * 34;
  }

  fprintf(stderr, "unsupported GGML tensor type: %u\n", type);
  die("this build supports only F32, F16, Q4_0 and Q8_0");
  return 0;
}

static float fp16_to_fp32(uint16_t h) {
  uint32_t sign = (uint32_t)(h & 0x8000) << 16;
  uint32_t exp = (h >> 10) & 0x1f;
  uint32_t mant = h & 0x3ff;
  uint32_t out;

  if (exp == 0) {
    if (mant == 0) {
      out = sign;
    } else {
      exp = 1;
      while ((mant & 0x400) == 0) {
        mant <<= 1;
        exp--;
      }
      mant &= 0x3ff;
      out = sign | ((exp + 112) << 23) | (mant << 13);
    }
  } else if (exp == 31) {
    out = sign | 0x7f800000u | (mant << 13);
  } else {
    out = sign | ((exp + 112) << 23) | (mant << 13);
  }

  float f;
  memcpy(&f, &out, sizeof(f));
  return f;
}

static void skip_scalar(FILE* f, uint32_t type) {
  switch (type) {
    case GGUF_TYPE_UINT8:
    case GGUF_TYPE_INT8:
    case GGUF_TYPE_BOOL:
      seek64(f, 1, SEEK_CUR);
      break;
    case GGUF_TYPE_UINT16:
    case GGUF_TYPE_INT16:
      seek64(f, 2, SEEK_CUR);
      break;
    case GGUF_TYPE_UINT32:
    case GGUF_TYPE_INT32:
    case GGUF_TYPE_FLOAT32:
      seek64(f, 4, SEEK_CUR);
      break;
    case GGUF_TYPE_UINT64:
    case GGUF_TYPE_INT64:
    case GGUF_TYPE_FLOAT64:
      seek64(f, 8, SEEK_CUR);
      break;
    case GGUF_TYPE_STRING: {
      char* s = read_string(f);
      free(s);
      break;
    }
    default:
      die("unsupported GGUF metadata scalar type");
  }
}

static uint64_t read_integer_value(FILE* f, uint32_t type) {
  switch (type) {
    case GGUF_TYPE_UINT8: {
      uint8_t x;
      fread(&x, 1, 1, f);
      return x;
    }
    case GGUF_TYPE_INT8: {
      int8_t x;
      fread(&x, 1, 1, f);
      return (uint64_t)x;
    }
    case GGUF_TYPE_UINT16:
      return read_u16(f);
    case GGUF_TYPE_INT16: {
      int16_t x;
      fread(&x, 2, 1, f);
      return (uint64_t)x;
    }
    case GGUF_TYPE_UINT32:
      return read_u32(f);
    case GGUF_TYPE_INT32:
      return (uint64_t)read_i32(f);
    case GGUF_TYPE_UINT64:
      return read_u64(f);
    case GGUF_TYPE_INT64:
      return (uint64_t)read_i64(f);
    default:
      die("metadata value is not an integer");
  }
  return 0;
}

static double read_number_value(FILE* f, uint32_t type) {
  if (type == GGUF_TYPE_FLOAT32)
    return read_f32(f);
  if (type == GGUF_TYPE_FLOAT64)
    return read_f64(f);
  return (double)read_integer_value(f, type);
}

static void skip_array(FILE* f, uint32_t elem_type, uint64_t count) {
  for (uint64_t i = 0; i < count; i++)
    skip_scalar(f, elem_type);
}

static Tensor* add_tensor(Model* m) {
  if (m->tensor_count >= m->tensor_cap) {
    m->tensor_cap = m->tensor_cap ? m->tensor_cap * 2 : 128;
    m->tensors = (Tensor*)realloc(m->tensors, sizeof(Tensor) * m->tensor_cap);
    if (!m->tensors)
      die("out of memory growing tensor table");
  }

  Tensor* t = &m->tensors[m->tensor_count++];
  memset(t, 0, sizeof(*t));
  return t;
}

static Tensor* find_tensor(Model* m, const char* name) {
  for (int i = 0; i < m->tensor_count; i++)
    if (strcmp(m->tensors[i].name, name) == 0)
      return &m->tensors[i];

  return NULL;
}

static Tensor* need_tensor(Model* m, const char* name) {
  Tensor* t = find_tensor(m, name);
  if (!t) {
    fprintf(stderr, "missing tensor: %s\n", name);
    die("model is not compatible with this small runtime");
  }
  return t;
}

static void set_token_array(Tokenizer* tok, char** items, int count) {
  tok->tokens = items;
  tok->vocab_size = count;
}

static void set_score_array(Tokenizer* tok, float* scores, int count) {
  if (tok->vocab_size && count != tok->vocab_size)
    fprintf(stderr, "warning: tokenizer score count differs from token count\n");
  tok->scores = scores;
}

static void parse_metadata(Model* m, FILE* f, uint64_t kv_count) {
  char architecture[64] = {0};

  m->alignment = GGUF_DEFAULT_ALIGNMENT;
  m->config.rms_eps = 1e-5f;
  m->config.rope_freq_base = 10000.0f;
  m->tok.bos_id = 1;
  m->tok.eos_id = 2;
  m->tok.unk_id = 0;
  m->tok.add_bos = true;

  for (uint64_t kv = 0; kv < kv_count; kv++) {
    char* key = read_string(f);
    uint32_t type = read_u32(f);

    if (strcmp(key, "general.architecture") == 0 && type == GGUF_TYPE_STRING) {
      char* s = read_string(f);
      strncpy(architecture, s, sizeof(architecture) - 1);
      free(s);
    } else if (strcmp(key, "general.alignment") == 0) {
      m->alignment = (int)read_integer_value(f, type);
    } else if (strcmp(key, "llama.embedding_length") == 0) {
      m->config.dim = (int)read_integer_value(f, type);
    } else if (strcmp(key, "llama.feed_forward_length") == 0) {
      m->config.hidden_dim = (int)read_integer_value(f, type);
    } else if (strcmp(key, "llama.block_count") == 0) {
      m->config.n_layers = (int)read_integer_value(f, type);
    } else if (strcmp(key, "llama.attention.head_count") == 0) {
      m->config.n_heads = (int)read_integer_value(f, type);
    } else if (strcmp(key, "llama.attention.head_count_kv") == 0) {
      m->config.n_kv_heads = (int)read_integer_value(f, type);
    } else if (strcmp(key, "llama.context_length") == 0) {
      m->config.model_context = (int)read_integer_value(f, type);
    } else if (strcmp(key, "llama.rope.dimension_count") == 0) {
      m->config.rope_dim = (int)read_integer_value(f, type);
    } else if (strcmp(key, "llama.rope.freq_base") == 0) {
      m->config.rope_freq_base = (float)read_number_value(f, type);
    } else if (strcmp(key, "llama.attention.layer_norm_rms_epsilon") == 0) {
      m->config.rms_eps = (float)read_number_value(f, type);
    } else if (strcmp(key, "tokenizer.ggml.bos_token_id") == 0) {
      m->tok.bos_id = (int)read_integer_value(f, type);
    } else if (strcmp(key, "tokenizer.ggml.eos_token_id") == 0) {
      m->tok.eos_id = (int)read_integer_value(f, type);
    } else if (strcmp(key, "tokenizer.ggml.unknown_token_id") == 0) {
      m->tok.unk_id = (int)read_integer_value(f, type);
    } else if (strcmp(key, "tokenizer.ggml.add_bos_token") == 0) {
      if (type == GGUF_TYPE_BOOL) {
        uint8_t b = 0;
        fread(&b, 1, 1, f);
        m->tok.add_bos = b != 0;
      } else {
        m->tok.add_bos = read_integer_value(f, type) != 0;
      }
    } else if (strcmp(key, "tokenizer.ggml.tokens") == 0 && type == GGUF_TYPE_ARRAY) {
      uint32_t elem_type = read_u32(f);
      uint64_t count = read_u64(f);

      if (elem_type != GGUF_TYPE_STRING)
        die("tokenizer.ggml.tokens is not a string array");

      char** items = (char**)xcalloc((size_t)count, sizeof(char*));
      for (uint64_t i = 0; i < count; i++)
        items[i] = read_string(f);

      set_token_array(&m->tok, items, (int)count);
    } else if (strcmp(key, "tokenizer.ggml.scores") == 0 && type == GGUF_TYPE_ARRAY) {
      uint32_t elem_type = read_u32(f);
      uint64_t count = read_u64(f);

      float* scores = (float*)xcalloc((size_t)count, sizeof(float));
      if (elem_type == GGUF_TYPE_FLOAT32) {
        for (uint64_t i = 0; i < count; i++)
          scores[i] = read_f32(f);
      } else {
        free(scores);
        skip_array(f, elem_type, count);
        scores = NULL;
      }

      if (scores)
        set_score_array(&m->tok, scores, (int)count);
    } else if (type == GGUF_TYPE_ARRAY) {
      uint32_t elem_type = read_u32(f);
      uint64_t count = read_u64(f);
      skip_array(f, elem_type, count);
    } else {
      skip_scalar(f, type);
    }

    free(key);
  }

  if (strcmp(architecture, "llama") != 0) {
    fprintf(stderr, "architecture: %s\n", architecture[0] ? architecture : "(missing)");
    die("only GGUF models with general.architecture = llama are supported");
  }

  if (!m->tok.tokens)
    die("GGUF does not contain tokenizer.ggml.tokens");

  m->config.vocab_size = m->tok.vocab_size;

  if (!m->tok.scores)
    m->tok.scores = (float*)xcalloc((size_t)m->tok.vocab_size, sizeof(float));
}

static void parse_tensor_infos(Model* m, FILE* f, uint64_t tensor_count) {
  for (uint64_t i = 0; i < tensor_count; i++) {
    Tensor* t = add_tensor(m);
    char* name = read_string(f);

    strncpy(t->name, name, sizeof(t->name) - 1);
    free(name);

    t->n_dims = read_u32(f);
    if (t->n_dims == 0 || t->n_dims > MAX_DIMS)
      die("unsupported tensor dimension count");

    for (uint32_t d = 0; d < t->n_dims; d++)
      t->ne[d] = read_u64(f);

    t->type = read_u32(f);
    t->offset = read_u64(f);
    t->size = ggml_tensor_bytes(t->type, t->ne, t->n_dims);
  }
}

static void connect_weights(Model* m) {
  Config* c = &m->config;
  Weights* w = &m->w;
  char name[128];

  w->token_embd = need_tensor(m, "token_embd.weight");
  w->output_norm = need_tensor(m, "output_norm.weight");
  w->output = find_tensor(m, "output.weight");
  if (!w->output)
    w->output = w->token_embd;

  w->attn_norm = (Tensor**)xcalloc(c->n_layers, sizeof(Tensor*));
  w->wq = (Tensor**)xcalloc(c->n_layers, sizeof(Tensor*));
  w->wk = (Tensor**)xcalloc(c->n_layers, sizeof(Tensor*));
  w->wv = (Tensor**)xcalloc(c->n_layers, sizeof(Tensor*));
  w->wo = (Tensor**)xcalloc(c->n_layers, sizeof(Tensor*));
  w->ffn_norm = (Tensor**)xcalloc(c->n_layers, sizeof(Tensor*));
  w->w_gate = (Tensor**)xcalloc(c->n_layers, sizeof(Tensor*));
  w->w_up = (Tensor**)xcalloc(c->n_layers, sizeof(Tensor*));
  w->w_down = (Tensor**)xcalloc(c->n_layers, sizeof(Tensor*));

  for (int l = 0; l < c->n_layers; l++) {
    snprintf(name, sizeof(name), "blk.%d.attn_norm.weight", l);
    w->attn_norm[l] = need_tensor(m, name);

    snprintf(name, sizeof(name), "blk.%d.attn_q.weight", l);
    w->wq[l] = need_tensor(m, name);

    snprintf(name, sizeof(name), "blk.%d.attn_k.weight", l);
    w->wk[l] = need_tensor(m, name);

    snprintf(name, sizeof(name), "blk.%d.attn_v.weight", l);
    w->wv[l] = need_tensor(m, name);

    snprintf(name, sizeof(name), "blk.%d.attn_output.weight", l);
    w->wo[l] = need_tensor(m, name);

    snprintf(name, sizeof(name), "blk.%d.ffn_norm.weight", l);
    w->ffn_norm[l] = need_tensor(m, name);

    snprintf(name, sizeof(name), "blk.%d.ffn_gate.weight", l);
    w->w_gate[l] = need_tensor(m, name);

    snprintf(name, sizeof(name), "blk.%d.ffn_up.weight", l);
    w->w_up[l] = need_tensor(m, name);

    snprintf(name, sizeof(name), "blk.%d.ffn_down.weight", l);
    w->w_down[l] = need_tensor(m, name);
  }
}

static void load_gguf(Model* m, const char* path) {
  memset(m, 0, sizeof(*m));

  FILE* f = fopen(path, "rb");
  if (!f)
    die("could not open GGUF file");

  char magic[4];
  if (fread(magic, 1, 4, f) != 4 || memcmp(magic, "GGUF", 4) != 0)
    die("not a GGUF file");

  uint32_t version = read_u32(f);
  if (version != GGUF_VERSION) {
    fprintf(stderr, "GGUF version: %u\n", version);
    die("this small runtime currently expects GGUF v3");
  }

  uint64_t tensor_count = read_u64(f);
  uint64_t kv_count = read_u64(f);

  if (tensor_count > 100000 || kv_count > 1000000)
    die("GGUF counts look unreasonable");

  parse_metadata(m, f, kv_count);
  parse_tensor_infos(m, f, tensor_count);

  long long p = tell64(f);
  long long data_start = (p + m->alignment - 1) / m->alignment * m->alignment;

  for (int i = 0; i < m->tensor_count; i++) {
    Tensor* t = &m->tensors[i];

    t->data = xmalloc(t->size);
    if (seek64(f, data_start + (long long)t->offset, SEEK_SET) != 0)
      die("failed to seek to tensor data");

    if (fread(t->data, 1, t->size, f) != t->size)
      die("failed reading tensor data");

    m->loaded_bytes += t->size;
  }

  fclose(f);

  Config* c = &m->config;

  if (c->dim <= 0 || c->hidden_dim <= 0 || c->n_layers <= 0 || c->n_heads <= 0)
    die("required llama metadata is missing");

  if (c->n_kv_heads <= 0)
    c->n_kv_heads = c->n_heads;

  c->head_dim = c->dim / c->n_heads;

  if (c->rope_dim <= 0)
    c->rope_dim = c->head_dim;

  if (c->model_context <= 0)
    c->model_context = 2048;

  if (c->dim % c->n_heads != 0)
    die("embedding length is not divisible by attention head count");

  connect_weights(m);
}

static float tensor_value_1d(const Tensor* t, int i) {
  if (t->type == GGML_TYPE_F32)
    return ((const float*)t->data)[i];

  if (t->type == GGML_TYPE_F16)
    return fp16_to_fp32(((const uint16_t*)t->data)[i]);

  die("1D tensor must be F32 or F16 in this runtime");
  return 0.0f;
}

static float dot_row(const Tensor* t, int row, const float* x) {
  int cols = (int)t->ne[0];
  size_t row_start = (size_t)row * (size_t)cols;
  float sum = 0.0f;

  if (t->type == GGML_TYPE_F32) {
    const float* w = (const float*)t->data + row_start;
    for (int i = 0; i < cols; i++)
      sum += w[i] * x[i];
    return sum;
  }

  if (t->type == GGML_TYPE_F16) {
    const uint16_t* w = (const uint16_t*)t->data + row_start;
    for (int i = 0; i < cols; i++)
      sum += fp16_to_fp32(w[i]) * x[i];
    return sum;
  }

  if (cols % 32 != 0)
    die("quantized matrix row is not divisible by 32");

  if (t->type == GGML_TYPE_Q4_0) {
    const uint8_t* base = (const uint8_t*)t->data;
    size_t blocks_per_row = (size_t)cols / 32;
    const uint8_t* rowp = base + (size_t)row * blocks_per_row * 18;

    for (size_t b = 0; b < blocks_per_row; b++) {
      const uint8_t* p = rowp + b * 18;
      uint16_t dh;
      memcpy(&dh, p, 2);
      float d = fp16_to_fp32(dh);
      const uint8_t* q = p + 2;
      int xoff = (int)b * 32;

      for (int j = 0; j < 16; j++) {
        int q0 = (q[j] & 0x0f) - 8;
        int q1 = (q[j] >> 4) - 8;
        sum += d * q0 * x[xoff + j];
        sum += d * q1 * x[xoff + j + 16];
      }
    }
    return sum;
  }

  if (t->type == GGML_TYPE_Q8_0) {
    const uint8_t* base = (const uint8_t*)t->data;
    size_t blocks_per_row = (size_t)cols / 32;
    const uint8_t* rowp = base + (size_t)row * blocks_per_row * 34;

    for (size_t b = 0; b < blocks_per_row; b++) {
      const uint8_t* p = rowp + b * 34;
      uint16_t dh;
      memcpy(&dh, p, 2);
      float d = fp16_to_fp32(dh);
      const int8_t* q = (const int8_t*)(p + 2);
      int xoff = (int)b * 32;

      for (int j = 0; j < 32; j++)
        sum += d * q[j] * x[xoff + j];
    }
    return sum;
  }

  die("unsupported matrix type");
  return 0.0f;
}

static void tensor_row_to_float(const Tensor* t, int row, float* out) {
  int cols = (int)t->ne[0];

  if (t->type == GGML_TYPE_F32) {
    memcpy(out, (const float*)t->data + (size_t)row * cols, cols * sizeof(float));
    return;
  }

  if (t->type == GGML_TYPE_F16) {
    const uint16_t* p = (const uint16_t*)t->data + (size_t)row * cols;
    for (int i = 0; i < cols; i++)
      out[i] = fp16_to_fp32(p[i]);
    return;
  }

  if (cols % 32 != 0)
    die("quantized embedding row is not divisible by 32");

  if (t->type == GGML_TYPE_Q4_0) {
    size_t blocks = (size_t)cols / 32;
    const uint8_t* rowp = (const uint8_t*)t->data + (size_t)row * blocks * 18;

    for (size_t b = 0; b < blocks; b++) {
      const uint8_t* p = rowp + b * 18;
      uint16_t dh;
      memcpy(&dh, p, 2);
      float d = fp16_to_fp32(dh);
      const uint8_t* q = p + 2;
      int off = (int)b * 32;

      for (int j = 0; j < 16; j++) {
        out[off + j] = d * ((q[j] & 0x0f) - 8);
        out[off + j + 16] = d * ((q[j] >> 4) - 8);
      }
    }
    return;
  }

  if (t->type == GGML_TYPE_Q8_0) {
    size_t blocks = (size_t)cols / 32;
    const uint8_t* rowp = (const uint8_t*)t->data + (size_t)row * blocks * 34;

    for (size_t b = 0; b < blocks; b++) {
      const uint8_t* p = rowp + b * 34;
      uint16_t dh;
      memcpy(&dh, p, 2);
      float d = fp16_to_fp32(dh);
      const int8_t* q = (const int8_t*)(p + 2);
      int off = (int)b * 32;

      for (int j = 0; j < 32; j++)
        out[off + j] = d * q[j];
    }
    return;
  }

  die("unsupported embedding type");
}

static void matvec_rows(const MatvecJob* job) {
  for (int r = job->row_begin; r < job->row_end; r++)
    job->y[r] = dot_row(job->t, r, job->x);
}

#ifdef _WIN32
static DWORD WINAPI matvec_thread_proc(LPVOID arg) {
  matvec_rows((const MatvecJob*)arg);
  return 0;
}
#else
static void* matvec_thread_proc(void* arg) {
  matvec_rows((const MatvecJob*)arg);
  return NULL;
}
#endif

static void matvec(const Tensor* t, const float* x, float* y) {
  if (t->n_dims != 2)
    die("matvec called with non-matrix tensor");

  int rows = (int)t->ne[1];
  int threads = g_threads;

  if (threads <= 1 || rows < threads * 8) {
    MatvecJob one = {t, x, y, 0, rows};
    matvec_rows(&one);
    return;
  }

  if (threads > rows)
    threads = rows;

  MatvecJob* jobs = (MatvecJob*)xcalloc(threads, sizeof(MatvecJob));

#ifdef _WIN32
  HANDLE* handles = (HANDLE*)xcalloc(threads, sizeof(HANDLE));
#else
  pthread_t* handles = (pthread_t*)xcalloc(threads, sizeof(pthread_t));
#endif

  for (int i = 0; i < threads; i++) {
    int begin = rows * i / threads;
    int end = rows * (i + 1) / threads;

    jobs[i].t = t;
    jobs[i].x = x;
    jobs[i].y = y;
    jobs[i].row_begin = begin;
    jobs[i].row_end = end;

#ifdef _WIN32
    handles[i] = CreateThread(NULL, 0, matvec_thread_proc, &jobs[i], 0, NULL);
    if (!handles[i])
      die("CreateThread failed");
#else
    if (pthread_create(&handles[i], NULL, matvec_thread_proc, &jobs[i]) != 0)
      die("pthread_create failed");
#endif
  }

#ifdef _WIN32
  WaitForMultipleObjects((DWORD)threads, handles, TRUE, INFINITE);
  for (int i = 0; i < threads; i++)
    CloseHandle(handles[i]);
#else
  for (int i = 0; i < threads; i++)
    pthread_join(handles[i], NULL);
#endif

  free(handles);
  free(jobs);
}

static void rmsnorm(float* out, const float* x, const Tensor* weight, int n, float eps) {
  double ss = 0.0;
  for (int i = 0; i < n; i++)
    ss += (double)x[i] * x[i];

  float scale = 1.0f / sqrtf((float)(ss / n) + eps);

  for (int i = 0; i < n; i++)
    out[i] = x[i] * scale * tensor_value_1d(weight, i);
}

static void rope(float* x, int heads, int head_dim, int rope_dim, int pos, float base) {
  if (rope_dim > head_dim)
    rope_dim = head_dim;

  if (rope_dim & 1)
    rope_dim--;

  for (int h = 0; h < heads; h++) {
    float* v = x + h * head_dim;

    for (int i = 0; i < rope_dim; i += 2) {
      float freq = powf(base, -(float)i / rope_dim);
      float angle = pos * freq;
      float c = cosf(angle);
      float s = sinf(angle);
      float a = v[i];
      float b = v[i + 1];

      v[i] = a * c - b * s;
      v[i + 1] = a * s + b * c;
    }
  }
}

static void softmax(float* x, int n) {
  float maxv = x[0];
  for (int i = 1; i < n; i++)
    if (x[i] > maxv)
      maxv = x[i];

  double sum = 0.0;
  for (int i = 0; i < n; i++) {
    x[i] = expf(x[i] - maxv);
    sum += x[i];
  }

  float inv = 1.0f / (float)sum;
  for (int i = 0; i < n; i++)
    x[i] *= inv;
}

static void allocate_state(State* s, const Config* c, int context) {
  memset(s, 0, sizeof(*s));
  s->context = context;

  int kv_dim = c->n_kv_heads * c->head_dim;

  s->x = (float*)xcalloc(c->dim, sizeof(float));
  s->xb = (float*)xcalloc(c->dim, sizeof(float));
  s->xb2 = (float*)xcalloc(c->dim, sizeof(float));
  s->q = (float*)xcalloc(c->dim, sizeof(float));
  s->k = (float*)xcalloc(kv_dim, sizeof(float));
  s->v = (float*)xcalloc(kv_dim, sizeof(float));
  s->att = (float*)xcalloc((size_t)c->n_heads * context, sizeof(float));
  s->gate = (float*)xcalloc(c->hidden_dim, sizeof(float));
  s->up = (float*)xcalloc(c->hidden_dim, sizeof(float));
  s->hidden = (float*)xcalloc(c->hidden_dim, sizeof(float));
  s->logits = (float*)xcalloc(c->vocab_size, sizeof(float));

  size_t cache_count = (size_t)c->n_layers * context * kv_dim;
  s->key_cache = (float*)xcalloc(cache_count, sizeof(float));
  s->value_cache = (float*)xcalloc(cache_count, sizeof(float));
}

static size_t state_bytes(const State* s, const Config* c) {
  int kv_dim = c->n_kv_heads * c->head_dim;
  size_t count = 0;

  count += (size_t)c->dim * 5;
  count += (size_t)c->hidden_dim * 3;
  count += (size_t)c->vocab_size;
  count += (size_t)c->n_heads * s->context;
  count += (size_t)c->n_layers * s->context * kv_dim * 2;

  return count * sizeof(float);
}

static float* forward(Model* m, State* s, int token, int pos) {
  Config* c = &m->config;
  Weights* w = &m->w;
  int dim = c->dim;
  int kv_dim = c->n_kv_heads * c->head_dim;
  int kv_mul = c->n_heads / c->n_kv_heads;

  tensor_row_to_float(w->token_embd, token, s->x);

  for (int l = 0; l < c->n_layers; l++) {
    rmsnorm(s->xb, s->x, w->attn_norm[l], dim, c->rms_eps);

    matvec(w->wq[l], s->xb, s->q);
    matvec(w->wk[l], s->xb, s->k);
    matvec(w->wv[l], s->xb, s->v);

    rope(s->q, c->n_heads, c->head_dim, c->rope_dim, pos, c->rope_freq_base);
    rope(s->k, c->n_kv_heads, c->head_dim, c->rope_dim, pos, c->rope_freq_base);

    size_t layer_offset = (size_t)l * s->context * kv_dim;
    float* k_here = s->key_cache + layer_offset + (size_t)pos * kv_dim;
    float* v_here = s->value_cache + layer_offset + (size_t)pos * kv_dim;

    memcpy(k_here, s->k, kv_dim * sizeof(float));
    memcpy(v_here, s->v, kv_dim * sizeof(float));

    for (int h = 0; h < c->n_heads; h++) {
      int kv_head = h / kv_mul;
      float* scores = s->att + (size_t)h * s->context;
      const float* qh = s->q + h * c->head_dim;

      for (int t = 0; t <= pos; t++) {
        const float* kh = s->key_cache + layer_offset + (size_t)t * kv_dim + kv_head * c->head_dim;

        float score = 0.0f;
        for (int i = 0; i < c->head_dim; i++)
          score += qh[i] * kh[i];

        scores[t] = score / sqrtf((float)c->head_dim);
      }

      softmax(scores, pos + 1);

      float* out = s->xb2 + h * c->head_dim;
      memset(out, 0, c->head_dim * sizeof(float));

      for (int t = 0; t <= pos; t++) {
        const float* vh =
            s->value_cache + layer_offset + (size_t)t * kv_dim + kv_head * c->head_dim;
        float a = scores[t];

        for (int i = 0; i < c->head_dim; i++)
          out[i] += a * vh[i];
      }
    }

    matvec(w->wo[l], s->xb2, s->xb);

    for (int i = 0; i < dim; i++)
      s->x[i] += s->xb[i];

    rmsnorm(s->xb, s->x, w->ffn_norm[l], dim, c->rms_eps);

    matvec(w->w_gate[l], s->xb, s->gate);
    matvec(w->w_up[l], s->xb, s->up);

    for (int i = 0; i < c->hidden_dim; i++) {
      float x = s->gate[i];
      float silu = x / (1.0f + expf(-x));
      s->hidden[i] = silu * s->up[i];
    }

    matvec(w->w_down[l], s->hidden, s->xb);

    for (int i = 0; i < dim; i++)
      s->x[i] += s->xb[i];
  }

  rmsnorm(s->xb, s->x, w->output_norm, dim, c->rms_eps);
  matvec(w->output, s->xb, s->logits);

  return s->logits;
}

static int token_lookup(const Tokenizer* tok, const char* text) {
  for (int i = 0; i < tok->vocab_size; i++)
    if (strcmp(tok->tokens[i], text) == 0)
      return i;
  return -1;
}

typedef struct {
  char* text;
  int id;
} Piece;

static int utf8_char_len(unsigned char c) {
  if ((c & 0x80) == 0)
    return 1;
  if ((c & 0xe0) == 0xc0)
    return 2;
  if ((c & 0xf0) == 0xe0)
    return 3;
  if ((c & 0xf8) == 0xf0)
    return 4;
  return 1;
}

static char* normalise_prompt(const char* text) {
  size_t n = strlen(text);
  size_t cap = n * 4 + 8;
  char* out = (char*)xmalloc(cap);
  size_t p = 0;

  // LLaMA sentencepiece normally starts with a word boundary
  const unsigned char marker[3] = {0xe2, 0x96, 0x81};
  memcpy(out + p, marker, 3);
  p += 3;

  for (size_t i = 0; i < n; i++) {
    if (text[i] == ' ') {
      memcpy(out + p, marker, 3);
      p += 3;
    } else {
      out[p++] = text[i];
    }
  }

  out[p] = 0;
  return out;
}

static int byte_fallback_id(const Tokenizer* tok, unsigned char b) {
  char name[16];
  snprintf(name, sizeof(name), "<0x%02X>", (unsigned)b);
  return token_lookup(tok, name);
}

static int encode(const Tokenizer* tok, const char* text, int** out_tokens) {
  char* norm = normalise_prompt(text);
  size_t n = strlen(norm);
  Piece* pieces = (Piece*)xcalloc(n + 8, sizeof(Piece));
  int count = 0;

  for (size_t i = 0; i < n;) {
    int len = utf8_char_len((unsigned char)norm[i]);
    if (i + len > n)
      len = 1;

    char piece_buf[8] = {0};
    memcpy(piece_buf, norm + i, len);

    int id = token_lookup(tok, piece_buf);

    if (id >= 0) {
      pieces[count].text = (char*)xmalloc((size_t)len + 1);
      memcpy(pieces[count].text, piece_buf, len + 1);
      pieces[count].id = id;
      count++;
    } else {
      for (int j = 0; j < len; j++) {
        unsigned char b = (unsigned char)norm[i + j];
        int bid = byte_fallback_id(tok, b);
        if (bid < 0)
          bid = tok->unk_id;

        char* one = (char*)xmalloc(2);
        one[0] = (char)b;
        one[1] = 0;

        pieces[count].text = one;
        pieces[count].id = bid;
        count++;
      }
    }

    i += len;
  }

  for (;;) {
    int best_at = -1;
    int best_id = -1;
    float best_score = -INFINITY;
    char* best_text = NULL;

    for (int i = 0; i + 1 < count; i++) {
      size_t a = strlen(pieces[i].text);
      size_t b = strlen(pieces[i + 1].text);
      char* merged = (char*)xmalloc(a + b + 1);

      memcpy(merged, pieces[i].text, a);
      memcpy(merged + a, pieces[i + 1].text, b + 1);

      int id = token_lookup(tok, merged);
      if (id >= 0 && tok->scores[id] > best_score) {
        free(best_text);
        best_text = merged;
        best_score = tok->scores[id];
        best_at = i;
        best_id = id;
      } else {
        free(merged);
      }
    }

    if (best_at < 0)
      break;

    free(pieces[best_at].text);
    free(pieces[best_at + 1].text);
    pieces[best_at].text = best_text;
    pieces[best_at].id = best_id;

    for (int j = best_at + 1; j + 1 < count; j++)
      pieces[j] = pieces[j + 1];

    count--;
  }

  int extra = tok->add_bos ? 1 : 0;
  int* ids = (int*)xmalloc((count + extra) * sizeof(int));
  int p = 0;

  if (tok->add_bos)
    ids[p++] = tok->bos_id;

  for (int i = 0; i < count; i++) {
    ids[p++] = pieces[i].id;
    free(pieces[i].text);
  }

  free(pieces);
  free(norm);

  *out_tokens = ids;
  return p;
}

static void print_token_piece(const Tokenizer* tok, int id, bool first_generated) {
  if (id < 0 || id >= tok->vocab_size)
    return;

  const char* s = tok->tokens[id];

  if (strncmp(s, "<0x", 3) == 0 && strlen(s) == 6 && s[5] == '>') {
    unsigned x = 0;
    if (sscanf(s + 3, "%2x", &x) == 1) {
      putchar((int)x);
      fflush(stdout);
      return;
    }
  }

  const unsigned char* p = (const unsigned char*)s;
  while (*p) {
    if (p[0] == 0xe2 && p[1] == 0x96 && p[2] == 0x81) {
      if (!first_generated)
        putchar(' ');
      p += 3;
    } else {
      putchar(*p++);
    }
  }

  fflush(stdout);
}

static int cmp_candidate_desc(const void* a, const void* b) {
  const Candidate* x = (const Candidate*)a;
  const Candidate* y = (const Candidate*)b;

  if (x->p < y->p)
    return 1;
  if (x->p > y->p)
    return -1;
  return 0;
}

static float random01(void) {
  return (float)rand() / ((float)RAND_MAX + 1.0f);
}

static int sample_token(float* logits, int vocab, float temperature, int top_k, float top_p) {
  if (temperature <= 0.0f) {
    int best = 0;
    for (int i = 1; i < vocab; i++)
      if (logits[i] > logits[best])
        best = i;
    return best;
  }

  Candidate* c = (Candidate*)xmalloc(vocab * sizeof(Candidate));
  float maxv = logits[0] / temperature;

  for (int i = 1; i < vocab; i++) {
    float v = logits[i] / temperature;
    if (v > maxv)
      maxv = v;
  }

  double sum = 0.0;
  for (int i = 0; i < vocab; i++) {
    c[i].id = i;
    c[i].p = expf(logits[i] / temperature - maxv);
    sum += c[i].p;
  }

  for (int i = 0; i < vocab; i++)
    c[i].p /= (float)sum;

  qsort(c, vocab, sizeof(Candidate), cmp_candidate_desc);

  int keep = vocab;
  if (top_k > 0 && top_k < keep)
    keep = top_k;

  if (top_p > 0.0f && top_p < 1.0f) {
    float cumulative = 0.0f;
    int pkeep = 0;

    while (pkeep < keep) {
      cumulative += c[pkeep].p;
      pkeep++;
      if (cumulative >= top_p)
        break;
    }

    if (pkeep < keep)
      keep = pkeep;
  }

  float kept_sum = 0.0f;
  for (int i = 0; i < keep; i++)
    kept_sum += c[i].p;

  float coin = random01() * kept_sum;
  float acc = 0.0f;
  int result = c[keep - 1].id;

  for (int i = 0; i < keep; i++) {
    acc += c[i].p;
    if (coin <= acc) {
      result = c[i].id;
      break;
    }
  }

  free(c);
  return result;
}

static double now_seconds(void) {
#ifdef _WIN32
  LARGE_INTEGER freq, value;
  QueryPerformanceFrequency(&freq);
  QueryPerformanceCounter(&value);
  return (double)value.QuadPart / freq.QuadPart;
#else
  struct timespec ts;
  clock_gettime(CLOCK_MONOTONIC, &ts);
  return ts.tv_sec + ts.tv_nsec / 1000000000.0;
#endif
}

static void free_model(Model* m) {
  for (int i = 0; i < m->tensor_count; i++)
    free(m->tensors[i].data);

  for (int i = 0; i < m->tok.vocab_size; i++)
    free(m->tok.tokens[i]);

  free(m->tok.tokens);
  free(m->tok.scores);
  free(m->tensors);

  free(m->w.attn_norm);
  free(m->w.wq);
  free(m->w.wk);
  free(m->w.wv);
  free(m->w.wo);
  free(m->w.ffn_norm);
  free(m->w.w_gate);
  free(m->w.w_up);
  free(m->w.w_down);
}

static void free_state(State* s) {
  free(s->x);
  free(s->xb);
  free(s->xb2);
  free(s->q);
  free(s->k);
  free(s->v);
  free(s->att);
  free(s->gate);
  free(s->up);
  free(s->hidden);
  free(s->logits);
  free(s->key_cache);
  free(s->value_cache);
}

static const char* arg_value(int argc, char** argv, const char* name) {
  for (int i = 1; i + 1 < argc; i++)
    if (strcmp(argv[i], name) == 0)
      return argv[i + 1];

  return NULL;
}

static bool has_arg(int argc, char** argv, const char* name) {
  for (int i = 1; i < argc; i++)
    if (strcmp(argv[i], name) == 0)
      return true;

  return false;
}

static int default_threads(void) {
#ifdef _WIN32
  SYSTEM_INFO info;
  GetSystemInfo(&info);
  int n = (int)info.dwNumberOfProcessors;
#else
  long nlong = sysconf(_SC_NPROCESSORS_ONLN);
  int n = nlong > 0 ? (int)nlong : 1;
#endif
  if (n > 8)
    n = 8;
  if (n < 1)
    n = 1;
  return n;
}

static void usage(const char* exe) {
  printf("CPU LLM inference in plain C\n\n");
  printf("usage:\n");
  printf("  %s model.gguf --prompt \"Hello\" [options]\n\n", exe);
  printf("options:\n");
  printf("  --tokens N          generated tokens, default 64\n");
  printf("  --context N         KV cache context, default min(model, 2048)\n");
  printf("  --threads N         CPU worker threads\n");
  printf("  --temperature X     default 0.8\n");
  printf("  --top-k N           default 40\n");
  printf("  --top-p X           default 0.95\n");
  printf("  --seed N            random seed\n");
  printf("  --info              load the model and print information only\n");
}

int main(int argc, char** argv) {
  if (argc < 2) {
    usage(argv[0]);
    return 1;
  }

  const char* model_path = argv[1];
  const char* prompt = arg_value(argc, argv, "--prompt");
  int max_tokens = 64;
  int context = 0;
  float temperature = 0.8f;
  int top_k = 40;
  float top_p = 0.95f;
  unsigned seed = (unsigned)time(NULL);

  const char* v;

  v = arg_value(argc, argv, "--tokens");
  if (v)
    max_tokens = atoi(v);

  v = arg_value(argc, argv, "--context");
  if (v)
    context = atoi(v);

  v = arg_value(argc, argv, "--threads");
  g_threads = v ? atoi(v) : default_threads();

  v = arg_value(argc, argv, "--temperature");
  if (v)
    temperature = (float)atof(v);

  v = arg_value(argc, argv, "--top-k");
  if (v)
    top_k = atoi(v);

  v = arg_value(argc, argv, "--top-p");
  if (v)
    top_p = (float)atof(v);

  v = arg_value(argc, argv, "--seed");
  if (v)
    seed = (unsigned)strtoul(v, NULL, 10);

  if (g_threads < 1)
    g_threads = 1;

  srand(seed);

  printf("loading %s...\n", model_path);

  Model model;
  double load_start = now_seconds();
  load_gguf(&model, model_path);
  double load_time = now_seconds() - load_start;

  Config* c = &model.config;

  if (context <= 0)
    context = c->model_context < 2048 ? c->model_context : 2048;

  if (context > c->model_context)
    fprintf(stderr, "warning: requested context is larger than model metadata context\n");

  printf("\nModel\n");
  printf("-----\n");
  printf("architecture     llama / GGUF v3\n");
  printf("layers           %d\n", c->n_layers);
  printf("embedding        %d\n", c->dim);
  printf("feed forward     %d\n", c->hidden_dim);
  printf("heads            %d\n", c->n_heads);
  printf("KV heads         %d\n", c->n_kv_heads);
  printf("vocabulary       %d\n", c->vocab_size);
  printf("model context    %d\n", c->model_context);
  printf("loaded tensors   %.2f GiB RAM\n", model.loaded_bytes / (1024.0 * 1024.0 * 1024.0));
  printf("load time        %.2f s\n", load_time);

  if (has_arg(argc, argv, "--info")) {
    free_model(&model);
    return 0;
  }

  if (!prompt)
    prompt = "Hello";

  State state;
  allocate_state(&state, c, context);

  printf("runtime state    %.2f MiB RAM\n", state_bytes(&state, c) / (1024.0 * 1024.0));
  printf("threads          %d\n\n", g_threads);

  int* prompt_tokens = NULL;
  int prompt_count = encode(&model.tok, prompt, &prompt_tokens);

  if (prompt_count <= 0)
    die("prompt encoded to zero tokens");

  if (prompt_count + max_tokens >= context) {
    max_tokens = context - prompt_count - 1;
    if (max_tokens < 0)
      max_tokens = 0;
    fprintf(stderr, "warning: generation shortened to fit KV cache context\n");
  }

  printf("Prompt tokens: %d\n", prompt_count);
  printf("Output:\n");
  printf("%s", prompt);
  fflush(stdout);

  double start = now_seconds();
  float* logits = NULL;
  int pos = 0;

  for (int i = 0; i < prompt_count; i++) {
    logits = forward(&model, &state, prompt_tokens[i], pos);
    pos++;
  }

  double after_prompt = now_seconds();
  int current = prompt_tokens[prompt_count - 1];
  bool first_piece = true;
  int generated = 0;

  for (int i = 0; i < max_tokens; i++) {
    int next = sample_token(logits, c->vocab_size, temperature, top_k, top_p);

    if (next == model.tok.eos_id)
      break;

    print_token_piece(&model.tok, next, first_piece);
    first_piece = false;
    generated++;

    current = next;
    logits = forward(&model, &state, current, pos);
    pos++;

    if (pos >= context)
      break;
  }

  double end = now_seconds();

  printf("\n\nStats\n");
  printf("-----\n");

  double prompt_time = after_prompt - start;
  double gen_time = end - after_prompt;

  if (prompt_time > 0.0)
    printf("prompt speed      %.2f tok/s\n", prompt_count / prompt_time);

  if (gen_time > 0.0)
    printf("generation speed  %.2f tok/s\n", generated / gen_time);

  printf("generated tokens  %d\n", generated);
  printf("RAM estimate      %.2f GiB\n",
         (model.loaded_bytes + state_bytes(&state, c)) / (1024.0 * 1024.0 * 1024.0));

  free(prompt_tokens);
  free_state(&state);
  free_model(&model);

  return 0;
}
