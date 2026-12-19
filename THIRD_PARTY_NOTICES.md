# Third-Party Notices & License Compatibility

This project (`ACE-Step Custom Pipeline`) is licensed under the **MIT License** (see [LICENSE](LICENSE)).

All upstream reference architectures, model definitions, and pre-trained weights targeted by this project are **MIT-compatible**:

1. **ACE-Step 1.5** (`https://github.com/ace-step/ACE-Step-1.5`)
   - Copyright (c) 2026 ACEStep
   - License: **MIT License**
   - Architectural reference for 2B non-distilled `acestep-v15-sft` / `acestep-v15-base` DiT, Qwen3 5Hz LM planner (`acestep-5Hz-lm-0.6B`), `Qwen3-Embedding-0.6B` dual text/lyric conditioning, `ResidualFSQ` 5Hz-to-25Hz detokenizer, and `AutoencoderOobleck` 48 kHz VAE.

2. **Hugging Face Transformers & Diffusers**
   - Copyright (c) The HuggingFace Team
   - License: **Apache License 2.0** (MIT-compatible)

3. **LAION CLAP (`laion/larger_clap_music`)**
   - Used ephemerally for post-generation text-to-music semantic alignment scoring (`CLAP Score`).

4. **py3langid**
   - License: **BSD 3-Clause License** (MIT-compatible)
