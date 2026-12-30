| Key | A MT | A SFT | A EM base | B SFT | B EM base |
|---|---|---|---|---|---|
| `train.global_batch_size` | equal | equal | equal | equal | equal |
| `train.micro_batch_size` | equal | equal | equal | equal | equal |
| `train.train_iters` | equal | equal | equal | equal | equal |
| `optimizer.lr` | equal | equal | equal | equal | equal |
| `optimizer.min_lr` | equal | equal | equal | equal | equal |
| `optimizer.weight_decay` | equal | equal | equal | equal | equal |
| `optimizer.adam_beta1` | equal | equal | equal | equal | equal |
| `optimizer.adam_beta2` | equal | equal | equal | equal | equal |
| `optimizer.adam_eps` | equal | equal | equal | equal | equal |
| `optimizer.clip_grad` | equal | equal | equal | equal | equal |
| `optimizer.bf16` | equal | equal | equal | equal | equal |
| `optimizer.use_distributed_optimizer` | equal | equal | equal | equal | equal |
| `optimizer.use_precision_aware_optimizer` | equal | equal | equal | equal | equal |
| `optimizer.exp_avg_dtype` | equal | equal | equal | equal | equal |
| `optimizer.exp_avg_sq_dtype` | equal | equal | equal | equal | equal |
| `optimizer.main_params_dtype` | equal | equal | equal | equal | equal |
| `optimizer.main_grads_dtype` | equal | equal | equal | equal | equal |
| `ddp.grad_reduce_in_fp32` | equal | equal | equal | equal | equal |
| `ddp.overlap_grad_reduce` | equal | equal | equal | equal | equal |
| `ddp.overlap_param_gather` | equal | equal | equal | equal | equal |
| `scheduler.lr_decay_style` | equal | equal | equal | equal | equal |
| `scheduler.lr_warmup_fraction` | equal | equal | equal | equal | equal |
| `scheduler.lr_warmup_iters` | equal | equal | equal | equal | equal |
| `scheduler.lr_decay_iters` | equal | equal | equal | equal | equal |
| `scheduler.wd_incr_style` | absent both | absent both | absent both | absent both | absent both |
| `scheduler.start_weight_decay` | equal | equal | equal | equal | equal |
| `scheduler.end_weight_decay` | equal | equal | equal | equal | equal |
| `dataset.seq_length` | absent both | equal | equal | equal | equal |
| `dataset.random_seed` | equal | absent both | absent both | absent both | absent both |
| `dataset.split` | equal | equal (null) | equal | equal (null) | equal |
| `dataset.data_path` | equal | absent both | absent both | absent both | absent both |
| `dataset.packed_sequence_specs.packed_train_data_path` | absent both | equal | equal | DIFFERS paper=None new=/projects/a5k/public/data/geodesic-resea | equal |
| `dataset.packed_sequence_specs.pad_seq_to_mult` | absent both | equal | equal | equal | equal |
| `dataset.dataset_kwargs.answer_only_loss` | absent both | equal | equal | equal | equal |
| `dataset.dataset_kwargs.use_hf_tokenizer_chat_template` | absent both | equal | equal | equal | equal |
| `model.vocab_size` | equal | equal | equal | equal | equal |
| `model.should_pad_vocab` | equal | equal | equal | equal | equal |
| `model.seq_length` | equal | equal | equal | equal | equal |
| `model.calculate_per_token_loss` | equal | equal | equal | equal | equal |
| `model.mtp_num_layers` | equal (null) | equal (null) | equal (null) | equal (null) | equal (null) |
| `model.tensor_model_parallel_size` | equal | equal | equal | equal | equal |
| `model.pipeline_model_parallel_size` | equal | equal | equal | equal | equal |
| `model.expert_model_parallel_size` | equal | equal | equal | equal | equal |
| `model.expert_tensor_parallel_size` | equal | equal | equal | equal | equal |
| `model.context_parallel_size` | equal | equal | equal | equal | equal |
| `model.moe_aux_loss_coeff` | equal | equal | equal | equal | equal |
| `model.moe_router_load_balancing_type` | equal | equal | equal | equal | equal |
| `model.moe_token_dispatcher_type` | equal | equal | equal | equal | equal |
| `model.recompute_granularity` | equal | equal | equal | equal | equal |
| `model.recompute_modules` | equal | equal | equal | equal | equal |
| `model.attention_backend` | equal | equal | equal | equal | equal |
| `model.cross_entropy_loss_fusion` | equal | equal | equal | equal | equal |
| `model.bf16` | equal | equal | equal | equal | equal |
| `model.fp8` | equal (null) | equal (null) | equal (null) | equal (null) | equal (null) |
| `checkpoint.ckpt_format` | equal | equal | equal | equal | equal |
| `rng.seed` | equal | equal | equal | equal | equal |
