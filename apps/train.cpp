#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <string>
#include <vector>

#include "slmpt/dataset.hpp"
#include "slmpt/model.hpp"
#include "slmpt/optimizer.hpp"
#include "slmpt/parallel.hpp"
#include "slmpt/sampling.hpp"
#include "slmpt/serialization.hpp"
#include "slmpt/tokenizer.hpp"

using namespace slmpt;

static const char* argval(int argc, char** argv, const char* key, const char* def) {
  const size_t kl = std::strlen(key);
  for (int i = 1; i < argc; ++i) {
    if (std::strcmp(argv[i], key) == 0 && i + 1 < argc) return argv[i + 1];
    if (std::strncmp(argv[i], key, kl) == 0 && argv[i][kl] == '=') return argv[i] + kl + 1;
  }
  return def;
}
static int argi(int argc, char** argv, const char* key, int def) {
  const char* v = argval(argc, argv, key, nullptr);
  return v ? std::atoi(v) : def;
}
static float argf(int argc, char** argv, const char* key, float def) {
  const char* v = argval(argc, argv, key, nullptr);
  return v ? static_cast<float>(std::atof(v)) : def;
}

static double now_s() {
  return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

int main(int argc, char** argv) {
  Config cfg;
  cfg.data = argval(argc, argv, "--data", cfg.data.c_str());
  cfg.tokenizer = argval(argc, argv, "--tokenizer", cfg.tokenizer.c_str());
  const std::string ids_path = argval(argc, argv, "--ids", "data/corpus.ids");
  cfg.out_dir = argval(argc, argv, "--out", cfg.out_dir.c_str());
  cfg.resume = argval(argc, argv, "--resume", "");
  cfg.n_embd = argi(argc, argv, "--embd", cfg.n_embd);
  cfg.n_layer = argi(argc, argv, "--layer", cfg.n_layer);
  cfg.n_head = argi(argc, argv, "--head", cfg.n_head);
  cfg.block = argi(argc, argv, "--block", cfg.block);
  cfg.batch = argi(argc, argv, "--batch", cfg.batch);
  cfg.mlp_hidden = argi(argc, argv, "--mlp", cfg.mlp_hidden);
  cfg.max_steps = argi(argc, argv, "--steps", cfg.max_steps);
  cfg.total_steps = argi(argc, argv, "--total-steps", cfg.total_steps);
  cfg.lr_floor = argf(argc, argv, "--lr-floor", cfg.lr_floor);
  cfg.warmup = argi(argc, argv, "--warmup", cfg.warmup);
  cfg.save_every = argi(argc, argv, "--save-every", cfg.save_every);
  cfg.sample_every = argi(argc, argv, "--sample-every", cfg.sample_every);
  cfg.lr = argf(argc, argv, "--lr", cfg.lr);
  cfg.weight_decay = argf(argc, argv, "--wd", cfg.weight_decay);
  cfg.grad_clip = argf(argc, argv, "--clip", cfg.grad_clip);
  cfg.rope_theta = argf(argc, argv, "--rope-theta", cfg.rope_theta);
  cfg.max_minutes = std::atof(argval(argc, argv, "--max-minutes", "0"));
  const int threads = argi(argc, argv, "--threads", (int)std::thread::hardware_concurrency());
  cfg.seed = (uint64_t)std::atoll(argval(argc, argv, "--seed", "1337"));

  set_threads(threads > 0 ? threads : 1);
  std::filesystem::create_directories(cfg.out_dir);

  // Tokenizer (byte-level fallback = empty merge table).
  BPETokenizer tok;
  if (tok.load(cfg.tokenizer)) {
    std::fprintf(stderr, "tokenizer: %s (vocab %d)\n", cfg.tokenizer.c_str(),
                 tok.vocab_size());
  } else {
    tok.set_merges({});
    std::fprintf(stderr, "tokenizer: %s not found, using raw bytes (vocab 256)\n",
                 cfg.tokenizer.c_str());
  }
  cfg.vocab = tok.vocab_size();

  Dataset ds;
  bool loaded = false;
  if (ds.load_ids(ids_path)) {
    loaded = true;
    std::fprintf(stderr, "data(ids): %s (%.2f M tokens)\n", ids_path.c_str(),
                 ds.size() / 1e6);
  } else if (ds.load_text(cfg.data, tok)) {
    loaded = true;
    std::fprintf(stderr, "data(text): %s (%.2f MB)\n", cfg.data.c_str(),
                 ds.size() / 1048576.0);
  }
  if (!loaded) {
    std::fprintf(stderr, "failed to load data: %s\n", cfg.data.c_str());
    return 1;
  }

  Model model(cfg);
  long params = 0;
  for (Param* p : model.params()) params += (long)p->size();
  std::printf("== KizuSmall ==\n");
  std::printf("arch: embd=%d layer=%d head=%d block=%d batch=%d mlp=%d vocab=%d\n",
              cfg.n_embd, cfg.n_layer, cfg.n_head, cfg.block, cfg.batch, model.hidden(),
              cfg.vocab);
  std::printf("params: %.2f M   threads: %d   rope_theta=%.0f\n", params / 1e6,
              get_threads(), cfg.rope_theta);
#if defined(__AVX512F__)
  std::printf("simd: AVX512+FMA (16-wide)   gemm: tiled broadcast\n");
#elif defined(__AVX2__)
  std::printf("simd: AVX2+FMA (8-wide)   gemm: tiled broadcast\n");
#elif defined(__ARM_NEON)
  std::printf("simd: NEON (4-wide)   gemm: tiled broadcast\n");
#else
  std::printf("simd: scalar   gemm: tiled broadcast\n");
#endif

  // Architecture fingerprint. The workflow compares it against the previous
  // run's and refuses to resume a checkpoint whose shape/vocab differs (the
  // tokenizer must match byte-for-byte, and a different n_embd would silently
  // fail to load). Written next to the checkpoint so it travels in the artifact.
  {
    FILE* af = std::fopen((cfg.out_dir + "/arch.txt").c_str(), "w");
    if (af) {
      std::fprintf(af, "embd=%d layer=%d head=%d block=%d vocab=%d\n", cfg.n_embd,
                   cfg.n_layer, cfg.n_head, cfg.block, cfg.vocab);
      std::fclose(af);
    }
  }

  long base_step = 0;
  if (!cfg.resume.empty()) {
    // Safety lock: a resume is only valid if the tokenizer used to build the
    // checkpoint is byte-identical to ours. Otherwise token ids would decode to
    // different text and the weights would be silently corrupted.
    std::string prev_tok;
    if (read_checkpoint_tokenizer(cfg.resume, prev_tok) && !prev_tok.empty() &&
        prev_tok != tok.to_string()) {
      std::fprintf(stderr,
                   "FATAL: tokenizer mismatch resuming from %s; refusing to corrupt "
                   "weights (rebuild with the same BPE vocabulary)\n",
                   cfg.resume.c_str());
      return 2;
    }
    if (load_checkpoint(model, cfg.resume, nullptr, &base_step))
      std::printf("resumed from %s (global step %ld, optimizer %s)\n", cfg.resume.c_str(),
                  base_step, base_step > 0 ? "restored" : "cold");
    else
      std::printf("WARN: could not resume from %s (starting fresh)\n", cfg.resume.c_str());
  }

  AdamW opt(cfg.lr, cfg.beta1, cfg.beta2, cfg.eps, cfg.weight_decay, cfg.grad_clip);
  Rng rng(cfg.seed ^ 0xABCDEFull);

  std::vector<int> toks, tgts;
  const std::string ckpt = cfg.out_dir + "/model.bin";
  const std::string samples = cfg.out_dir + "/samples.txt";
  const std::string tok_blob = tok.to_string();
  SampleParams sp;
  sp.temperature = 0.8f;
  sp.top_k = 40;
  sp.top_p = 0.9f;
  sp.repetition_penalty = 1.15f;
  sp.max_new = 160;
  sp.stop = "<|end|>";
  const std::string probe =
      "<|system|>\nVocê é o KizuSmall, uma IA pequena de terminal que fala português.\n"
      "<|user|>\nOlá! Quem é você?\n<|assistant|>\n";

  const double t0 = now_s();
  const double budget = cfg.max_minutes > 0 ? cfg.max_minutes * 60.0 : 1e18;
  double last_log = t0;
  int last_step = 0;
  long tokens_seen = 0;
  long gstep = base_step;  // continues across runs for Adam bias correction

  // Optional phase profiling: SLMPT_PROFILE=1 prints where the step time goes.
  const char* prof_env = std::getenv("SLMPT_PROFILE");
  const bool prof = prof_env && prof_env[0] && std::strcmp(prof_env, "0") != 0;
  double pf_fwd = 0, pf_ce = 0, pf_bwd = 0, pf_opt = 0;
  double pf_win = t0;

  for (int step = 1; step <= cfg.max_steps; ++step) {
    ++gstep;
    ds.random_batch(rng, cfg.batch, cfg.block, toks, tgts);
    double w_fwd = 0, w_ce = 0, w_bwd = 0;
    const float loss = prof
        ? model.train_step_prof(toks.data(), tgts.data(), cfg.batch, cfg.block,
                                &w_fwd, &w_ce, &w_bwd)
        : model.train_step(toks.data(), tgts.data(), cfg.batch, cfg.block);
    pf_fwd += w_fwd; pf_ce += w_ce; pf_bwd += w_bwd;

    float lr = cfg.lr;
    if (gstep <= cfg.warmup) {
      lr *= static_cast<float>(gstep) / cfg.warmup;
    } else if (cfg.total_steps > 0) {
      // Anneal on the GLOBAL step, which survives resumes.  A per-run
      // wall-clock (or per-run step) cosine restarts at the top of every resumed
      // run, so the model is repeatedly kicked back to the peak lr and the
      // held-out loss oscillates instead of falling (observed: ppl bouncing
      // 22.3 / 23.5 / 23.4 across three consecutive runs, each ending at lr~0).
      // The global schedule never restarts; it lands on lr_floor (not 0) so a
      // long continuous job keeps improving slowly instead of freezing.
      float p = static_cast<float>(gstep - cfg.warmup) /
                static_cast<float>(cfg.total_steps - cfg.warmup + 1);
      p = std::min(1.f, std::max(0.f, p));
      const float cos = 0.5f * (1.f + std::cos(3.14159265f * p));
      lr *= cfg.lr_floor + (1.f - cfg.lr_floor) * cos;
    } else {
      float p = 0.f;
      if (cfg.max_minutes > 0) {
        // Anneal by wall-clock: whatever runner speed we draw, the cosine ends
        // at ~lr 0 exactly when the time budget runs out.  A step-based schedule
        // silently misses the endpoint on a slower runner, leaving the model
        // un-annealed (the main cause of a worse final loss).
        p = static_cast<float>((now_s() - t0) / budget);
      } else if (cfg.max_steps <= 200000) {
        p = static_cast<float>(step - cfg.warmup) / (cfg.max_steps - cfg.warmup + 1);
      }
      p = std::min(1.f, std::max(0.f, p));
      lr *= 0.5f * (1.f + std::cos(3.14159265f * p));
    }
    opt.set_lr(lr);
    const double pe = now_s();
    opt.step(model.params(), static_cast<int>(gstep));
    pf_opt += now_s() - pe;

    tokens_seen += (long)cfg.batch * cfg.block;
    const double t = now_s();
    if (step % 10 == 0 || step == 1) {
      const double dt = t - last_log;
      const int dsteps = step - last_step;
      const double tps = dt > 0 ? (dsteps * (double)cfg.batch * cfg.block) / dt : 0;
      const double gflops = tps * model.flops_per_token() / 1e9;
      std::printf("step %6d | loss %.4f | lr %.2e | gnorm %.2f | %.0f tok/s | %.0f GFLOP/s | %.1f min\n",
                  step, loss, lr, opt.last_grad_norm(), tps, gflops, (t - t0) / 60.0);
      std::fflush(stdout);
      last_log = t;
      last_step = step;
    }

    if (prof && step % 10 == 0) {
      const double n = 10.0;
      const double win = (t - pf_win);
      std::printf("  [prof] fwd %.2f ms | ce %.2f ms | bwd %.2f ms | opt %.2f ms | other %.2f ms (step %.2f ms)\n",
                  pf_fwd / n * 1e3, pf_ce / n * 1e3, pf_bwd / n * 1e3, pf_opt / n * 1e3,
                  (win - (pf_fwd + pf_ce + pf_bwd + pf_opt)) / n * 1e3, win / n * 1e3);
      std::fflush(stdout);
      pf_fwd = pf_ce = pf_bwd = pf_opt = 0;
      pf_win = t;
    }

    if (cfg.sample_every > 0 && step % cfg.sample_every == 0) {
      std::string text = generate(model, tok, probe, sp, rng);
      FILE* f = std::fopen(samples.c_str(), "a");
      if (f) {
        std::fprintf(f, "=== step %d ===\n%s\n\n", step, text.c_str());
        std::fclose(f);
      }
      std::printf("  [sample] %s\n", text.c_str());
      std::fflush(stdout);
    }

    if (cfg.save_every > 0 && step % cfg.save_every == 0) {
      save_checkpoint(model, ckpt, tok_blob, gstep);
      std::printf("  [saved] %s\n", ckpt.c_str());
    }
    if ((t - t0) > budget) {
      std::printf("time budget reached at step %d\n", step);
      break;
    }
  }

  save_checkpoint(model, ckpt, tok_blob, gstep);
  std::string text = generate(model, tok, probe, sp, rng);
  std::printf("\nfinal sample:\n%s\n", text.c_str());
  std::printf("saved checkpoint: %s\n", ckpt.c_str());
  return 0;
}
