## Methods audit

**1. No exposed/trained model or contamination contrast.**  
The panel contains only three models labeled `role: "broad"`; there is no documented Futoshiki-trained/exposed model, no matched unexposed control, and no training-exposure metadata. The claim is about “models trained on Futoshiki,” but the design cannot estimate a training-exposure effect. Any size-related accuracy drop is equally consistent with general task difficulty.  
**Falsifies conclusion if:** a documented Futoshiki-trained model and matched unexposed controls are evaluated and the size × exposure interaction is null—i.e., trained models do not show a larger 5/6-board drop relative to controls than on 4×4.

**2. Severe underpower and unstable estimates.**  
`items_per_cell = 3`, `samples = 1`, and set cells range from 1 to 5. Many CIs are degenerate (`[0, 1]`, `[1, 1]`, `[0, 0]`), and the native ranking flip has bootstrap swap share `0.4895`. This is not adequate to support a generalization claim, especially with missing 7×7 coverage and only level 0.  
**Falsifies conclusion if:** an adequately powered, repeated-seed, item-clustered analysis shows the 4×4 → 5/6 accuracy drop is small, CI-inclusive of zero, or not larger for trained models.

**3. Parse/truncation and generator/prompt confounds.**  
Many larger-board cells have `ok = 0` or `truncated = 1`, especially `synlogic`/`native` at sizes 5–6; `max_tokens = 8192` and `reasoning_effort = "low"` may induce length/parser failures. Native vs canonical results differ sharply, generator gaps are inconsistent, and generation reports 4 unsolvable items. Larger-board “accuracy” may therefore measure output truncation, prompt format, parser behavior, or generator quality rather than generalization.  
**Falsifies conclusion if:** after fixing token limits, prompt/parser handling, and generator validation, the size effect disappears; or fully parsed accuracy shows no size-dependent drop; or generator/prompt effects fully explain the apparent decline.

**Bottom line:** the current evidence does not support the claim. The key falsification test is a properly powered comparison of a known Futoshiki-trained model against matched controls, with parse/truncation failures removed and generator/prompt effects controlled; if the trained model’s size slope is not worse than controls, the conclusion fails.