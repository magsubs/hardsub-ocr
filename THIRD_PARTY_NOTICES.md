# Third-party notices

## PaddleOCR / PaddleX / PP-OCRv5 (Apache-2.0)

- Projects: PaddleOCR <https://github.com/PaddlePaddle/PaddleOCR> and
  PaddleX <https://github.com/PaddlePaddle/PaddleX>
- License: Apache License 2.0
- Copyright (c) PaddlePaddle Authors.

This crate contains an independent Rust re-implementation, on top of candle, of
the PP-OCRv5 *mobile* text detector (PP-LCNet backbone + DB head) and text
recognizer (PP-LCNet backbone + SVTR neck + CTC head), including the
pre-/post-processing parameters (input normalization, DB box thresholds and
unclip ratio, CTC greedy decoding). The network architecture and these
parameters are derived from PaddleOCR. No PaddleOCR source code is copied.

### Model weights and character dictionary (downloaded, not redistributed)

This repository does **not** contain model weights or the recognizer character
dictionary. On first use, `CandleOcrEngine::load` downloads them from the
official PaddlePaddle organization on Hugging Face, pinned to a repository
revision and verified by SHA-256:

| File (local name) | Source | Revision | SHA-256 |
|---|---|---|---|
| `pp-ocrv5-mobile-det.safetensors` | <https://huggingface.co/PaddlePaddle/PP-OCRv5_mobile_det_safetensors> (`model.safetensors`) | `c5041d225cf951ff06900ab81a3c7d543c45e2ad` | `c49eea87d579f931c79bf29ac1ffb1b3166f86f6811b8e46b982bb66e3f0f287` |
| `pp-ocrv5-mobile-rec.safetensors` | <https://huggingface.co/PaddlePaddle/PP-OCRv5_mobile_rec_safetensors> (`model.safetensors`) | `485a9a9781535ad477de3b1eea5f96a2e7300d8d` | `0bce74901be5dc8aef6d62a09eef40e46d9687fe7b087b37639e80f5d80219a3` |
| `pp-ocrv5-mobile-rec-charset.json` | same repository (`preprocessor_config.json`, contains the character dictionary) | `485a9a9781535ad477de3b1eea5f96a2e7300d8d` | `66c17f46fe813495d27e2c246de2256b5d7388780b8c87861f0fb47c5043427f` |

Both Hugging Face repositories declare `license: apache-2.0`. Users who
redistribute the downloaded files must comply with the Apache License 2.0.

## Test fixture

`tests/fixtures/subtitle_frame.png` is rendered from
`tests/fixtures/subtitle_frame.svg` (synthetic gradient + one line of text) and
contains no third-party footage. The text was rendered with Noto Sans CJK SC
(SIL Open Font License 1.1); the font itself is not included.
