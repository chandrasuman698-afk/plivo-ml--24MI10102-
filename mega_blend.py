import torch
import synth
import similarity as sim

# Widened + more phonetically varied than the original 3 — the hidden
# scorer uses sentences you've never seen, so don't let your search
# overfit to just 3 fixed lines.
SENTENCES = [
    "The quick brown fox jumps over the lazy dog.",
    "Please confirm your order number after the beep.",
    "I will call you back tomorrow at three thirty.",
    "Could you repeat the address, please?",
    "Your appointment is scheduled for the fourteenth of July.",
]


def fitness(voice, target_emb, texts):
    """Similarity to target, penalized for clipping/distortion so the
    search doesn't drift into degraded audio that resemblyzer likes but
    a human (or the hidden intelligibility gate) would reject."""
    total = 0.0
    for t in texts:
        wav = synth.synthesize(t, voice)
        sim_score = sim.similarity_to_target(wav, target_emb)
        clip_ratio = (abs(wav) > 0.98).mean()
        total += sim_score - 0.5 * clip_ratio
    return total / len(texts)


def random_weights(n):
    raw = torch.rand(n)
    return raw / raw.sum()


def main():
    print("Initializing Multi-Voice Hill-Climbing Search...")
    target = sim.target_embedding("../reference")
    stock = synth.stock_voices()

    top_names = ["af_nova", "zm_yunxia", "if_sara", "hf_beta", "af_heart"]
    try:
        voice_list = [stock[name] for name in top_names]
    except KeyError as e:
        print(f"Missing voice: {e}")
        return

    # --- Phase 1: a short random-search warm start (find a decent region) ---
    warm_iters = 20
    best_score = 0.6154  # your known baseline to beat
    best_weights = None
    best_tensor = None

    print(f"\n-- warm start: {warm_iters} random blends --")
    for i in range(1, warm_iters + 1):
        weights = random_weights(len(top_names))
        cand = sum(w * v for w, v in zip(weights, voice_list))
        score = fitness(cand, target, SENTENCES)
        if score > best_score:
            best_score = score
            best_weights = weights
            best_tensor = cand
            print(f"  iter {i:3d}  new best {best_score:.4f}")

    if best_weights is None:
        # nothing beat baseline in warm start; start hill-climbing from
        # an even random mix anyway so phase 2 still has a seed
        best_weights = random_weights(len(top_names))
        best_tensor = sum(w * v for w, v in zip(best_weights, voice_list))
        best_score = fitness(best_tensor, target, SENTENCES)

    # --- Phase 2: hill-climb from the best warm-start point ---
    climb_iters = 80
    step_size = 0.08
    improvement_count = 0

    print(f"\n-- hill-climbing: up to {climb_iters} iters --")
    for i in range(1, climb_iters + 1):
        noise = torch.randn(len(top_names)) * step_size
        weights = (best_weights + noise).clamp(min=0)
        weights = weights / weights.sum()

        cand = sum(w * v for w, v in zip(weights, voice_list))
        score = fitness(cand, target, SENTENCES)

        if score > best_score:
            best_score = score
            best_weights = weights
            best_tensor = cand
            improvement_count += 1

            weight_strings = [f"{top_names[j]}: {weights[j]:.2f}"
                               for j in range(len(top_names))]
            print(f"\n--- NEW HIGH SCORE: {best_score:.4f} ---")
            print(f"Iter {i:3d} | Recipe: {', '.join(weight_strings)}")

            torch.save(best_tensor, "voice.pt")

            import soundfile as sf
            sf.write("listen_current_champ.wav",
                      synth.synthesize(SENTENCES[0], best_tensor), synth.SR)

            if improvement_count % 5 == 0:
                input(f"Improvement #{improvement_count} — listen to "
                      f"listen_current_champ.wav, then press Enter to "
                      f"continue...")

    print(f"\nSearch complete. Best score: {best_score:.4f}")

if __name__ == "__main__":
    main()