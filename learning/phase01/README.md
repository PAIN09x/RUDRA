# RUDRA Phase 01 — Founder Learning Guide (Manual Study + Gujarati Notes)

Welcome to **Phase 01 of RUDRA** by **TEAM HIND**!  
You can run the full working RUDRA training engine right away—you do **not** have to finish all textbooks first. Use this guide as your bridge between the *Zero to LLM Engineer* books and the real code in `src/indian_ai_lab/`.

## Textbook Alignment (*Zero to LLM Engineer*)
- **Volume 01 (Computer & Python Foundations):** CLI commands (`rudra train`), JSON configs, file paths, `.venv`.
- **Volume 02 (Advanced Python & Software Engineering):** Modular packages (`data/`, `training/`, `storage/`, `monitoring/`), dataclasses, type hints, `pytest`, Git branches & GitHub PRs.
- **Volume 03 (Mathematics for AI):** Weighted averages for gradient accumulation, L2 norm for gradient clipping, cosine decay curves.
- **Volume 04 (Neural Networks & PyTorch):** `ExperimentalMLP`, `AdamW` moments (`exp_avg`, `exp_avg_sq`), `LambdaLR` schedulers, deterministic RNG.
- **Volume 06 (GPU & CUDA Engineering):** 4 GB VRAM budgeting, host RSS monitoring, genuine CUDA OOM recovery, deterministic CUDA vs CPU floating-point differences.

---

## Every Engine Component Explained (English + ગુજરાતી)

1. **Training Loop (`training/engine.py`)**  
   *English:* Repeats forward pass -> loss -> backward pass -> optimizer update across epochs and steps.  
   *ગુજરાતી:* મોડેલને વારંવાર ડેટા બતાવીને ભૂલ (loss) માપવી અને તેના weights ને ધીમે ધીમે સુધારવાની પ્રક્રિયા.

2. **Loss Calculation (`training/metrics.py`)**  
   *English:* Cross-entropy loss measures how far predictions are from true labels.  
   *ગુજરાતી:* મોડેલનો અંદાજ સાચા જવાબથી કેટલો દૂર છે તેનું માપ (`loss` જેટલો ઓછો, મોડેલ તેટલું સારું).

3. **Gradient Accumulation (`window_total_samples`)**  
   *English:* Instead of fitting 64 samples in VRAM at once, we run smaller micro-batches (e.g., 32 + 32), scale each by `n_k / N_window`, and sum gradients before `optimizer.step()`.  
   *ગુજરાતી:* 4 GB VRAM ઓછી હોવાથી મોટો batch એકસાથે ન ચાલે, એટલે નાના micro-batches ના gradients ભેગા (accumulate) કરીને એક મોટા batch જેવું જ પરિણામ મેળવવું.

4. **Gradient Clipping (`clip_grad_norm_`)**  
   *English:* Caps total gradient vector length (`max_grad_norm = 1.0`) so sudden spikes cannot destabilize weights.  
   *ગુજરાતી:* જો અચાનક gradient બહુ મોટું થઈ જાય તો તેને મર્યાદામાં રાખવું જેથી training બગડે નહીં.

5. **Optimizer Updates (`AdamW`) & Optimizer State**  
   *English:* `AdamW` keeps two moving-average tensors (`exp_avg`, `exp_avg_sq`) for every weight—not just the weights themselves!  
   *ગુજરાતી:* `AdamW` દરેક weight માટે જૂની ગતિ (momentum) યાદ રાખે છે, એટલે resume કરતી વખતે optimizer state પણ સાચવવો જરૂરી છે.

6. **Learning-Rate Scheduling (`LambdaLR` Warmup + Cosine)**  
   *English:* Starts with a gentle warmup, then smoothly lowers the learning rate along a cosine curve so training settles cleanly.  
   *ગુજરાતી:* શરૂઆતમાં નાના પગલાં (warmup) અને પછી ધીમે ધીમે learning rate ઘટાડવો જેથી મોડેલ સ્થિર થાય.

7. **Deterministic Data Ordering (`DeterministicEpochSampler`)**  
   *English:* Uses an explicit `(seed, epoch, cursor)` so pausing at step 40 and resuming runs the exact remaining samples in the exact same order.  
   *ગુજરાતી:* કયા ક્રમમાં ડેટા વંચાઈ રહ્યો છે અને ક્યાં અટક્યા હતા (cursor) તે યાદ રાખવું જેથી resume કરવા પર એક પણ sample છૂટે કે બેવડાય નહીં.

8. **Immutable Resumable Checkpoints (`storage/training_checkpoint.py`)**  
   *English:* Saves `model.safetensors`, `optimizer.safetensors`, `state.json` (RNG + scheduler + cursor), and `manifest.json` (SHA-256) into a staging folder first, verifies everything, and only then publishes `step_XXXXXX/` and `latest.json`.  
   *ગુજરાતી:* નવું checkpoint પહેલા અલગ staging folder માં સંપૂર્ણ ચકાસાય છે અને પછી જ publish થાય છે, જેથી અધવચ્ચે crash થાય તો જૂનું સારું checkpoint સુરક્ષિત રહે.
