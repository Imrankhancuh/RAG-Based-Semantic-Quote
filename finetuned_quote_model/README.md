---
tags:
- sentence-transformers
- sentence-similarity
- feature-extraction
- dense
- generated_from_trainer
- dataset_size:250
- loss:MultipleNegativesRankingLoss
base_model: sentence-transformers/all-MiniLM-L6-v2
widget:
- source_sentence: '“the saddest aspect of life right now is that science gathers
    knowledge faster than society gathers wisdom.” Author: isaac asimov Tags: [''life'',
    ''science'', ''wisdom'']'
  sentences:
  - “a ship is safe in harbor, but that's not what ships are for.”
  - “what you do, the way you think, makes you beautiful.”
  - “the saddest aspect of life right now is that science gathers knowledge faster
    than society gathers wisdom.”
- source_sentence: '“if the world were merely seductive, that would be easy. if it
    were merely challenging, that would be no problem. but i arise in the morning
    torn between a desire to improve the world and a desire to enjoy the world. this
    makes it hard to plan the day.” Author: e.b. white Tags: [''activism'', ''humor'',
    ''life'', ''pleasure'']'
  sentences:
  - “some people have a way with words, and other people...oh, uh, not have way.”
  - “if the world were merely seductive, that would be easy. if it were merely challenging,
    that would be no problem. but i arise in the morning torn between a desire to
    improve the world and a desire to enjoy the world. this makes it hard to plan
    the day.”
  - “... a mind needs books as a sword needs a whetstone, if it is to keep its edge.”
- source_sentence: '“life can only be understood backwards; but it must be lived forwards.”
    Author: sã ̧ren kierkegaard Tags: [''future'', ''life'', ''past'', ''reflection'',
    ''understanding'']'
  sentences:
  - “life can only be understood backwards; but it must be lived forwards.”
  - “do you think i'm pretty?i think you're beautifulbeautiful?you are so beautiful,
    it hurts sometimes.”
  - “name one hero who was happy."i considered. heracles went mad and killed his family;
    theseus lost his bride and father; jason's children and new wife were murdered
    by his old; bellerophon killed the chimera but was crippled by the fall from pegasus'
    back."you can't." he was sitting up now, leaning forward."i can't.""i know. they
    never let you be famous and happy." he lifted an eyebrow. "i'll tell you a secret.""tell
    me." i loved it when he was like this."i'm going to be the first." he took my
    palm and held it to his. "swear it.""why me?""because you're the reason. swear
    it.""i swear it," i said, lost in the high color of his cheeks, the flame in his
    eyes."i swear it," he echoed.we sat like that a moment, hands touching. he grinned."i
    feel like i could eat the world raw.”
- source_sentence: '“the past is a place of reference, not a place of residence; the
    past is a place of learning, not a place of living.” Author: roy t. bennett, Tags:
    [''inspirational'', ''life-and-living'', ''life-lessons'']'
  sentences:
  - “the past is a place of reference, not a place of residence; the past is a place
    of learning, not a place of living.”
  - “if we have no peace, it is because we have forgotten that we belong to each other.”
  - '“the major problemâ€”one of the major problems, for there are severalâ€”one of
    the many major problems with governing people is that of whom you get to do it;
    or rather of who manages to get people to let them do it to them. to summarize:
    it is a well-known fact that those people who must want to rule people are, ipso
    facto, those least suited to do it. to summarize the summary: anyone who is capable
    of getting themselves made president should on no account be allowed to do the
    job.”'
- source_sentence: '“respect was invented to cover the empty place where love should
    be.” Author: leo tolstoy, Tags: [''love'', ''respect'']'
  sentences:
  - “respect was invented to cover the empty place where love should be.”
  - “the darker the night, the brighter the stars,  the deeper the grief, the closer
    is god!”
  - “if peeta and i were both to die, or they thought we were....my fingers fumble
    with the pouch on my belt, freeing it. peeta sees it and his hand clamps on my
    wrist. "no, i won't let you." "trust me," i whisper. he holds my gaze for a long
    moment then lets go. i loosen the top of the pouch and pour a few spoonfuls of
    berries into his palm. then i fill my own. "on the count of three?" peeta leans
    down and kisses me once, very gently. "the count of three," he says. we stand,
    our backs pressed together, our empty hands locked tight. "hold them out. i want
    everyone to see," he says. i spread out my fingers, and the dark berries glisten
    in the sun. i give peeta's hand one last squeeze as a signal, as a good-bye, and
    we begin counting. "one." maybe i'm wrong. "two." maybe they don't care if we
    both die. "three!" it's too late to change my mind. i lift my hand to my mouth
    taking one last look at the world. the berries have just passed my lips when the
    trumpets begin to blare. the frantic voice of claudius templesmith shouts above
    them. "stop! stop! ladies and gentlemen, i am pleased to present the victors of
    the 74th hunger games, katniss everdeen and peeta mellark! i give you - the tributes
    of district 12!”
pipeline_tag: sentence-similarity
library_name: sentence-transformers
---

# SentenceTransformer based on sentence-transformers/all-MiniLM-L6-v2

This is a [sentence-transformers](https://www.SBERT.net) model finetuned from [sentence-transformers/all-MiniLM-L6-v2](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2). It maps sentences & paragraphs to a 384-dimensional dense vector space and can be used for semantic textual similarity, semantic search, paraphrase mining, text classification, clustering, and more.

## Model Details

### Model Description
- **Model Type:** Sentence Transformer
- **Base model:** [sentence-transformers/all-MiniLM-L6-v2](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2) <!-- at revision c9745ed1d9f207416be6d2e6f8de32d1f16199bf -->
- **Maximum Sequence Length:** 256 tokens
- **Output Dimensionality:** 384 dimensions
- **Similarity Function:** Cosine Similarity
<!-- - **Training Dataset:** Unknown -->
<!-- - **Language:** Unknown -->
<!-- - **License:** Unknown -->

### Model Sources

- **Documentation:** [Sentence Transformers Documentation](https://sbert.net)
- **Repository:** [Sentence Transformers on GitHub](https://github.com/huggingface/sentence-transformers)
- **Hugging Face:** [Sentence Transformers on Hugging Face](https://huggingface.co/models?library=sentence-transformers)

### Full Model Architecture

```
SentenceTransformer(
  (0): Transformer({'max_seq_length': 256, 'do_lower_case': False, 'architecture': 'BertModel'})
  (1): Pooling({'word_embedding_dimension': 384, 'pooling_mode_cls_token': False, 'pooling_mode_mean_tokens': True, 'pooling_mode_max_tokens': False, 'pooling_mode_mean_sqrt_len_tokens': False, 'pooling_mode_weightedmean_tokens': False, 'pooling_mode_lasttoken': False, 'include_prompt': True})
  (2): Normalize()
)
```

## Usage

### Direct Usage (Sentence Transformers)

First install the Sentence Transformers library:

```bash
pip install -U sentence-transformers
```

Then you can load this model and run inference.
```python
from sentence_transformers import SentenceTransformer

# Download from the 🤗 Hub
model = SentenceTransformer("sentence_transformers_model_id")
# Run inference
sentences = [
    "“respect was invented to cover the empty place where love should be.” Author: leo tolstoy, Tags: ['love', 'respect']",
    '“respect was invented to cover the empty place where love should be.”',
    '“the darker the night, the brighter the stars,  the deeper the grief, the closer is god!”',
]
embeddings = model.encode(sentences)
print(embeddings.shape)
# [3, 384]

# Get the similarity scores for the embeddings
similarities = model.similarity(embeddings, embeddings)
print(similarities)
# tensor([[1.0000, 0.8553, 0.3195],
#         [0.8553, 1.0000, 0.3443],
#         [0.3195, 0.3443, 1.0000]])
```

<!--
### Direct Usage (Transformers)

<details><summary>Click to see the direct usage in Transformers</summary>

</details>
-->

<!--
### Downstream Usage (Sentence Transformers)

You can finetune this model on your own dataset.

<details><summary>Click to expand</summary>

</details>
-->

<!--
### Out-of-Scope Use

*List how the model may foreseeably be misused and address what users ought not to do with the model.*
-->

<!--
## Bias, Risks and Limitations

*What are the known or foreseeable issues stemming from this model? You could also flag here known failure cases or weaknesses of the model.*
-->

<!--
### Recommendations

*What are recommendations with respect to the foreseeable issues? For example, filtering explicit content.*
-->

## Training Details

### Training Dataset

#### Unnamed Dataset

* Size: 250 training samples
* Columns: <code>sentence_0</code> and <code>sentence_1</code>
* Approximate statistics based on the first 250 samples:
  |         | sentence_0                                                                          | sentence_1                                                                          |
  |:--------|:------------------------------------------------------------------------------------|:------------------------------------------------------------------------------------|
  | type    | string                                                                              | string                                                                              |
  | details | <ul><li>min: 21 tokens</li><li>mean: 68.55 tokens</li><li>max: 256 tokens</li></ul> | <ul><li>min: 10 tokens</li><li>mean: 44.21 tokens</li><li>max: 256 tokens</li></ul> |
* Samples:
  | sentence_0                                                                                                                                                                         | sentence_1                                                                                                                |
  |:-----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|:--------------------------------------------------------------------------------------------------------------------------|
  | <code>“i don't hate you.. i just don't like that you exist” Author: gena showalter, Tags: ['antipathy', 'dislike', 'funny', 'hatred']</code>                                       | <code>“i don't hate you.. i just don't like that you exist”</code>                                                        |
  | <code>“there is no real ending. itâ€tms just the place where you stop the story.” Author: frank herbert Tags: ['endings', 'happy-endings', 'writing']</code>                       | <code>“there is no real ending. itâ€tms just the place where you stop the story.”</code>                                  |
  | <code>“the saddest aspect of life right now is that science gathers knowledge faster than society gathers wisdom.” Author: isaac asimov Tags: ['life', 'science', 'wisdom']</code> | <code>“the saddest aspect of life right now is that science gathers knowledge faster than society gathers wisdom.”</code> |
* Loss: [<code>MultipleNegativesRankingLoss</code>](https://sbert.net/docs/package_reference/sentence_transformer/losses.html#multiplenegativesrankingloss) with these parameters:
  ```json
  {
      "scale": 20.0,
      "similarity_fct": "cos_sim",
      "gather_across_devices": false
  }
  ```

### Training Hyperparameters
#### Non-Default Hyperparameters

- `per_device_train_batch_size`: 16
- `per_device_eval_batch_size`: 16
- `num_train_epochs`: 1
- `multi_dataset_batch_sampler`: round_robin

#### All Hyperparameters
<details><summary>Click to expand</summary>

- `overwrite_output_dir`: False
- `do_predict`: False
- `eval_strategy`: no
- `prediction_loss_only`: True
- `per_device_train_batch_size`: 16
- `per_device_eval_batch_size`: 16
- `per_gpu_train_batch_size`: None
- `per_gpu_eval_batch_size`: None
- `gradient_accumulation_steps`: 1
- `eval_accumulation_steps`: None
- `torch_empty_cache_steps`: None
- `learning_rate`: 5e-05
- `weight_decay`: 0.0
- `adam_beta1`: 0.9
- `adam_beta2`: 0.999
- `adam_epsilon`: 1e-08
- `max_grad_norm`: 1
- `num_train_epochs`: 1
- `max_steps`: -1
- `lr_scheduler_type`: linear
- `lr_scheduler_kwargs`: None
- `warmup_ratio`: 0.0
- `warmup_steps`: 0
- `log_level`: passive
- `log_level_replica`: warning
- `log_on_each_node`: True
- `logging_nan_inf_filter`: True
- `save_safetensors`: True
- `save_on_each_node`: False
- `save_only_model`: False
- `restore_callback_states_from_checkpoint`: False
- `no_cuda`: False
- `use_cpu`: False
- `use_mps_device`: False
- `seed`: 42
- `data_seed`: None
- `jit_mode_eval`: False
- `bf16`: False
- `fp16`: False
- `fp16_opt_level`: O1
- `half_precision_backend`: auto
- `bf16_full_eval`: False
- `fp16_full_eval`: False
- `tf32`: None
- `local_rank`: 0
- `ddp_backend`: None
- `tpu_num_cores`: None
- `tpu_metrics_debug`: False
- `debug`: []
- `dataloader_drop_last`: False
- `dataloader_num_workers`: 0
- `dataloader_prefetch_factor`: None
- `past_index`: -1
- `disable_tqdm`: False
- `remove_unused_columns`: True
- `label_names`: None
- `load_best_model_at_end`: False
- `ignore_data_skip`: False
- `fsdp`: []
- `fsdp_min_num_params`: 0
- `fsdp_config`: {'min_num_params': 0, 'xla': False, 'xla_fsdp_v2': False, 'xla_fsdp_grad_ckpt': False}
- `fsdp_transformer_layer_cls_to_wrap`: None
- `accelerator_config`: {'split_batches': False, 'dispatch_batches': None, 'even_batches': True, 'use_seedable_sampler': True, 'non_blocking': False, 'gradient_accumulation_kwargs': None}
- `parallelism_config`: None
- `deepspeed`: None
- `label_smoothing_factor`: 0.0
- `optim`: adamw_torch_fused
- `optim_args`: None
- `adafactor`: False
- `group_by_length`: False
- `length_column_name`: length
- `project`: huggingface
- `trackio_space_id`: trackio
- `ddp_find_unused_parameters`: None
- `ddp_bucket_cap_mb`: None
- `ddp_broadcast_buffers`: False
- `dataloader_pin_memory`: True
- `dataloader_persistent_workers`: False
- `skip_memory_metrics`: True
- `use_legacy_prediction_loop`: False
- `push_to_hub`: False
- `resume_from_checkpoint`: None
- `hub_model_id`: None
- `hub_strategy`: every_save
- `hub_private_repo`: None
- `hub_always_push`: False
- `hub_revision`: None
- `gradient_checkpointing`: False
- `gradient_checkpointing_kwargs`: None
- `include_inputs_for_metrics`: False
- `include_for_metrics`: []
- `eval_do_concat_batches`: True
- `fp16_backend`: auto
- `push_to_hub_model_id`: None
- `push_to_hub_organization`: None
- `mp_parameters`: 
- `auto_find_batch_size`: False
- `full_determinism`: False
- `torchdynamo`: None
- `ray_scope`: last
- `ddp_timeout`: 1800
- `torch_compile`: False
- `torch_compile_backend`: None
- `torch_compile_mode`: None
- `include_tokens_per_second`: False
- `include_num_input_tokens_seen`: no
- `neftune_noise_alpha`: None
- `optim_target_modules`: None
- `batch_eval_metrics`: False
- `eval_on_start`: False
- `use_liger_kernel`: False
- `liger_kernel_config`: None
- `eval_use_gather_object`: False
- `average_tokens_across_devices`: True
- `prompts`: None
- `batch_sampler`: batch_sampler
- `multi_dataset_batch_sampler`: round_robin
- `router_mapping`: {}
- `learning_rate_mapping`: {}

</details>

### Framework Versions
- Python: 3.10.3
- Sentence Transformers: 5.2.0
- Transformers: 4.57.5
- PyTorch: 2.9.1+cpu
- Accelerate: 1.12.0
- Datasets: 4.5.0
- Tokenizers: 0.22.2

## Citation

### BibTeX

#### Sentence Transformers
```bibtex
@inproceedings{reimers-2019-sentence-bert,
    title = "Sentence-BERT: Sentence Embeddings using Siamese BERT-Networks",
    author = "Reimers, Nils and Gurevych, Iryna",
    booktitle = "Proceedings of the 2019 Conference on Empirical Methods in Natural Language Processing",
    month = "11",
    year = "2019",
    publisher = "Association for Computational Linguistics",
    url = "https://arxiv.org/abs/1908.10084",
}
```

#### MultipleNegativesRankingLoss
```bibtex
@misc{henderson2017efficient,
    title={Efficient Natural Language Response Suggestion for Smart Reply},
    author={Matthew Henderson and Rami Al-Rfou and Brian Strope and Yun-hsuan Sung and Laszlo Lukacs and Ruiqi Guo and Sanjiv Kumar and Balint Miklos and Ray Kurzweil},
    year={2017},
    eprint={1705.00652},
    archivePrefix={arXiv},
    primaryClass={cs.CL}
}
```

<!--
## Glossary

*Clearly define terms in order to be accessible across audiences.*
-->

<!--
## Model Card Authors

*Lists the people who create the model card, providing recognition and accountability for the detailed work that goes into its construction.*
-->

<!--
## Model Card Contact

*Provides a way for people who have updates to the Model Card, suggestions, or questions, to contact the Model Card authors.*
-->