import torch
import synth
import similarity as sim

# Copied directly from your search.py to ensure identical scoring metrics
SENTENCES = [
    "The quick brown fox jumps over the lazy dog.",
    "Please confirm your order number after the beep.",
    "I will call you back tomorrow at three thirty.",
]

def fitness(voice, target_emb, texts):
    total = 0.0
    for t in texts:
        wav = synth.synthesize(t, voice)
        total += sim.similarity_to_target(wav, target_emb)
    return total / len(texts)

def main():
    print("Starting Super-Blend Search...")
    
    # 1. Load the target embedding
    target = sim.target_embedding("../reference")
    
    # 2. LOAD THE TOP 2 VOICES
    # Look at your very first blend.py terminal output.
    # Replace these strings with the exact names of the top 2 scoring voices (e.g., "af_heart")
    name_1 ="af_nova"
    name_2 ="zm_yunxia"

    stock = synth.stock_voices()
    try:
        voice_a = stock[name_1]
        voice_b = stock[name_2]
    except KeyError:
        print(f"ERROR: You must replace 'REPLACE_ME_1' and 'REPLACE_ME_2' with the actual voice names!")
        print("Available voices:", list(stock.keys())[:5], "...")
        return

    best_score = 0
    best_weight = 0
    best_tensor = None

    # 3. Sweep the ratios
    for weight in range(10, 95, 5):
        alpha = weight / 100.0
        beta = 1.0 - alpha
        
        # The Convex Combination
        cand = (alpha * voice_a) + (beta * voice_b)
        
        # Evaluate
        score = fitness(cand, target, SENTENCES)
        print(f"Testing Ratio {alpha:.2f} {name_1} / {beta:.2f} {name_2} -> Score: {score:.4f}")
        
        if score > best_score:
            best_score = score
            best_weight = alpha
            best_tensor = cand

    # 4. Save the Winner
    print(f"\n--- DONE ---")
    print(f"WINNER: Ratio {best_weight:.2f} / {1.0-best_weight:.2f}")
    print(f"Final Optimized Score: {best_score:.4f}")
    
    torch.save(best_tensor, "voice.pt")
    
    # Generate final audio for the ear test
    import soundfile as sf
    sf.write("listen_final_blend.wav", synth.synthesize(SENTENCES[0], best_tensor), synth.SR)
    print("Saved winning tensor to voice.pt. Ready for submission.")

if __name__ == "__main__":
    main()
