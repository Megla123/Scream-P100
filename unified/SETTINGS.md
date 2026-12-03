# Scream P100 settings reference

This reference is generated from [settings_reference.json](settings_reference.json). The launcher reads the same file when you run `--help` or `--help-settings`. See the [configuration guide](CONFIGURATION.md) for examples and precedence rules.

Worker and adapter options extend this reference through the option maps. The pinned backend defines their additional flags and limits. See the [worker and adapter interfaces](CONFIGURATION.md#backend-option-interfaces).

- [Launch controls and commands](#launch-controls-and-commands)
- [Launcher settings](#launcher-settings)
- [Sampling](#sampling)
- [Worker options](#worker-options)
- [Server options](#server-options)
- [Worker and server environment](#worker-and-server-environment)
- [Strata run configuration](#strata-run-configuration)

## Launch controls and commands

### `config`

Select the user configuration file.

- **Command line** `--config PATH / --cookbook PATH`
- **Environment** `SP100_CONFIG`
- **Valid values** Path to a readable JSON object. Omit it to use shipped profiles and other supplied inputs.
- **Legacy names and notes** SCREAM_CONFIG · --cookbook · cookbook
- **Related settings** `environment_prefix, legacy_names`

### `profile`

Select a named profile and its ancestors.

- **JSON paths** `profile`
- **Command line** `--profile NAME / --recipe NAME`
- **Environment** `SP100_PROFILE`
- **Valid values** A shipped or file-defined profile name. Omit it to apply the default profile when enabled. JSON null selects no explicit profile.
- **Legacy names and notes** SCREAM_PROFILE · --recipe · recipe
- **Related settings** `profiles.<profile>.extends, ignore_default_profile`

### `ignore_default_profile`

Skip automatic inheritance of the default profile.

- **JSON paths** `ignore_default_profile`
- **Command line** `--ignore-default-profile / --ignore-default-recipe`
- **Environment** `SP100_IGNORE_DEFAULT_PROFILE`
- **Valid values** Boolean. Default false. Use --no-ignore-default-profile or --no-ignore-default-recipe to restore automatic inheritance. An explicit selection or extends: default still applies the profile.
- **Legacy names and notes** SCREAM_IGNORE_DEFAULT_PROFILE · --ignore-default-recipe · --no-ignore-default-recipe
- **Related settings** `profile`

### `environment_precedence`

Choose which source wins between JSON and the environment.

- **JSON paths** `environment_precedence`
- **Command line** `--environment-precedence VALUE`
- **Environment** `SP100_ENVIRONMENT_PRECEDENCE`
- **Valid values** config (default) or environment. The command line keeps highest source priority.
- **Legacy names and notes** SCREAM_ENVIRONMENT_PRECEDENCE
- **Related settings** `legacy_name_precedence`

### `environment_prefix`

Set the namespace for launcher inputs.

- **JSON paths** `environment_prefix`
- **Command line** `--environment-prefix VALUE`
- **Environment** `SP100_ENVIRONMENT_PREFIX`
- **Valid values** Uppercase letters, digits, and single underscores, starting with a letter. The built-in prefix is shown in Environment. File discovery uses the bootstrap prefix.
- **Related settings** `config, environment_precedence`

### `legacy_names`

Enable legacy input aliases in configured mode.

- **JSON paths** `legacy_names`
- **Command line** `--legacy-names / --no-legacy-names`
- **Environment** `SP100_LEGACY_NAMES`
- **Valid values** Boolean. Default false. Use --no-legacy-names to override a file or bootstrap environment that enables it.
- **Related settings** `legacy_name_precedence, config`

### `legacy_name_precedence`

Choose the winning spelling when canonical and legacy names coexist in one source.

- **JSON paths** `legacy_name_precedence`
- **Command line** `--legacy-name-precedence VALUE`
- **Environment** `SP100_LEGACY_NAME_PRECEDENCE`
- **Valid values** canonical (default) or legacy. A conflict is reported to standard error with names only.
- **Related settings** `legacy_names, environment_precedence`

### `settings`

Supply file-wide launcher settings.

- **JSON paths** `settings`
- **Valid values** JSON object. It applies beneath profile settings.

### `profiles`

Define or customize named profiles.

- **JSON paths** `profiles`
- **Valid values** JSON object keyed by nonempty profile names. The shipped definitions are in builtin_profiles.json.
- **Related settings** `profile, profiles.<profile>.extends, profiles.<profile>.settings`

### `profiles.<profile>.extends`

Inherit settings from a named parent profile.

- **JSON paths** `profiles.<profile>.extends`
- **Valid values** A known profile name or null. Cycles are invalid. The default profile has no parent. Omission preserves a shipped parent.
- **Related settings** `profile, ignore_default_profile`

### `profiles.<profile>.settings`

Provide the settings that a profile adds or overrides.

- **JSON paths** `profiles.<profile>.settings`
- **Valid values** JSON object with the same keys as settings. A child overrides any ancestor settings that it supplies.
- **Related settings** `settings, profiles.<profile>.extends`

### `export_profile`

Export a profile as versioned JSON.

- **Command line** `--export-profile FILE / --export-recipe FILE`
- **Valid values** Path to a new file, or - for standard output. Resolves the selected file's declarations and profile inheritance without launch overrides.
- **Legacy names and notes** --export-recipe · export_recipe
- **Related settings** `config, profile, import_profile`

### `import_profile`

Import an exported profile into a configuration file.

- **Command line** `--import-profile FILE / --import-recipe FILE`
- **Valid values** Path to version 1 profile JSON. Use --config to select the destination and --profile to give the new entry a different name. An existing profile name is rejected.
- **Legacy names and notes** --import-recipe · import_recipe
- **Related settings** `config, profile, export_profile, parent_profile`

### `parent_profile`

Choose a parent for an imported profile.

- **Command line** `--parent-profile NAME / --parent-recipe NAME`
- **Valid values** An existing shipped or file-defined profile name. Use with --import-profile. The new entry supplies differences against the inherited settings.
- **Legacy names and notes** --parent-recipe · parent_recipe
- **Related settings** `import_profile, profiles.<profile>.extends`

### `help`

Show the canonical launcher options.

- **Command line** `-h, --help`
- **Valid values** Use -h or --help.
- **Related settings** `help_settings`

### `help_settings`

Read the packaged settings reference.

- **Command line** `--help-settings [NAME]`
- **Valid values** Omit the name for the full reference. Supply a canonical name, JSON path, or a supported legacy alias to look up an individual entry.
- **Related settings** `help`

### `print_settings`

Print the resolved launcher settings as JSON and exit.

- **Command line** `--print-settings`
- **Valid values** Boolean command flag. The result can contain configured credentials and precedes adapter device planning and saved tuning.
- **Related settings** `create_recipe, environment_precedence, profile`

### `create_recipe`

Write an importable Recipe with the resolved launcher settings and Ingredients.

- **Command line** `--create-recipe FILE`
- **Valid values** Supply a new output file. The snapshot uses the same configuration sources as --print-settings, omits credentials and exits without launching.
- **Related settings** `print_settings, export_profile, import_profile`

### `set`

Override one setting or a member of a settings map.

- **Command line** `--set KEY=JSON`
- **Valid values** Repeat --set KEY=JSON as needed. For an object nested below a first-level map member, pass the member's whole object.
- **Related settings** `settings, engine_options, env, strata_settings`

### `configured`

Force configured dispatch at the native executable.

- **Command line** `--configured`
- **Valid values** Use as the first argument when --backend would otherwise select raw worker dispatch.
- **Related settings** `backend, mode`

### `list_backends`

List the worker implementations compiled into the executable.

- **Command line** `--list-backends`
- **Valid values** Use as the only argument to the native executable.
- **Related settings** `backend`

## Launcher settings

### `backend`

Choose the worker implementation.

- **JSON paths** `settings.backend, profiles.<profile>.settings.backend`
- **Command line** `--backend VALUE`
- **Environment** `SP100_BACKEND`
- **Valid values** ink2_v1, strata-inkling, strata, strata-split, or llama-cpp. Native backend availability depends on the build. llama-cpp launches an external llama-server. The internal default is null.
- **Legacy names and notes** SCREAM_BACKEND
- **Related settings** `profile, mode, model`

### `mode`

Choose HTTP serving or a direct worker invocation.

- **JSON paths** `settings.mode, profiles.<profile>.settings.mode`
- **Command line** `--mode VALUE`
- **Environment** `SP100_MODE`
- **Valid values** serve (default) or native. Server options apply to serve mode. llama-cpp requires serve.
- **Legacy names and notes** SCREAM_MODE
- **Related settings** `backend, server_options, engine_options`

### `binary`

Select the unified executable used for worker dispatch.

- **JSON paths** `settings.binary, profiles.<profile>.settings.binary`
- **Command line** `--binary VALUE`
- **Environment** `SP100_BINARY`
- **Valid values** Path to an executable. Default is the invoked executable, or the development build path from the Python entry point.
- **Legacy names and notes** SCREAM_BINARY
- **Related settings** `backend`

### `llama_server`

Select the external executable for the llama-cpp backend.

- **JSON paths** `settings.llama_server, profiles.<profile>.settings.llama_server`
- **Command line** `--llama-server VALUE`
- **Environment** `SP100_LLAMA_SERVER`
- **Valid values** Executable path or null (default). When unset, the launcher finds llama-server on PATH. Use a build that supports the model architecture and desired acceleration.
- **Legacy names and notes** SCREAM_LLAMA_SERVER
- **Related settings** `backend, model, server_options.api_key_file`

### `host`

Bind the HTTP service to this address.

- **JSON paths** `settings.host, profiles.<profile>.settings.host`
- **Command line** `--host VALUE`
- **Environment** `SP100_HOST`
- **Valid values** Nonempty listener address. Default 127.0.0.1.
- **Legacy names and notes** SCREAM_HOST
- **Related settings** `port, mode`

### `port`

Bind the HTTP service to this TCP port.

- **JSON paths** `settings.port, profiles.<profile>.settings.port`
- **Command line** `--port VALUE`
- **Environment** `SP100_PORT`
- **Valid values** Integer 0–65535. Default 8080. Port 0 requests an ephemeral test port.
- **Legacy names and notes** SCREAM_PORT
- **Related settings** `host, mode`

### `data_dir`

Locate conventional Megla files.

- **JSON paths** `settings.data_dir, profiles.<profile>.settings.data_dir`
- **Command line** `--data-dir VALUE`
- **Environment** `SP100_DATA_DIR`
- **Valid values** Directory or null (default). Supplies conventional model, drafter, projector, and Python paths when applicable.
- **Legacy names and notes** SCREAM_DATA_DIR
- **Related settings** `model, server_python, vision_device, num_passes`

### `model`

Select the worker's model.

- **JSON paths** `settings.model, profiles.<profile>.settings.model, profiles.<profile>.ingredients.model.file`
- **Command line** `--model VALUE`
- **Environment** `SP100_MODEL`
- **Valid values** Model file or supported model directory, or null (default). Relative paths are resolved from the launch directory. In a profile, ingredients.model.file supplies the same value when settings.model is absent. The worker validates the format and architecture.
- **Legacy names and notes** --native · SCREAM_MODEL
- **Related settings** `backend, data_dir, strata_config`

### `context`

Set the inference context length in tokens.

- **JSON paths** `settings.context, profiles.<profile>.settings.context`
- **Command line** `--context VALUE`
- **Environment** `SP100_CONTEXT`
- **Valid values** Integer 1–2147483647 or null (default). Model and worker limits apply. Megla HTTP defaults to 32768 and caps it at 524288.
- **Legacy names and notes** --ctx · --max-context · SCREAM_CONTEXT
- **Related settings** `model, backend`

### `num_passes`

Select the number of times the looped layers are visited.

- **JSON paths** `settings.num_passes, profiles.<profile>.settings.num_passes`
- **Command line** `--num-passes VALUE`
- **Environment** `SP100_NUM_PASSES`
- **Valid values** Positive integer or null (default, trained count). Flash-Next takes one pass. Inkling is capped at its trained count. Reduced Inkling counts require disabling model drafters and, for Megla, layer dumps.
- **Legacy names and notes** SCREAM_NUM_PASSES
- **Related settings** `backend, engine_options.draft, engine_options.mtp`

### `inkling_cards`

Select Megla Inkling's one-card or two-card execution layout.

- **JSON paths** `settings.inkling_cards, profiles.<profile>.settings.inkling_cards`
- **Command line** `--inkling-cards VALUE`
- **Environment** `SP100_INKLING_CARDS`
- **Valid values** 1 or 2, or null (default, two cards). The one-card layout uses GPU ordinal zero within the visible device list and keeps excess experts in host memory. It defaults to generation without a model drafter.
- **Legacy names and notes** SCREAM_INKLING_CARDS · INK2_CARDS
- **Related settings** `backend, env.cuda_visible_devices, inkling_drafter, env.ink2_1c_plan, env.ink2_1c_cache_mb`

### `inkling_drafter`

Select the standard Megla Inkling draft weights by name.

- **JSON paths** `settings.inkling_drafter, profiles.<profile>.settings.inkling_drafter`
- **Command line** `--inkling-drafter VALUE`
- **Environment** `SP100_INKLING_DRAFTER`
- **Valid values** auto (default), dflash2, dspark, or off. Named drafters require data_dir and the trained three passes. On two cards, auto prefers a prepared DFlash 2 GGUF over DSpark. On one card, auto leaves drafting off unless an explicit draft file is configured. Use engine_options.mtp for a custom file or null to clear it. Explicit selections follow source precedence. Within one layer, choose either a named selection or an explicit file.
- **Legacy names and notes** SCREAM_INKLING_DRAFTER · INK2_DRAFTER
- **Related settings** `data_dir, num_passes, inkling_cards, engine_options.mtp, env.ink2_oa_mtp, env.ink2_d2_qmin`

### `inkling_draft_verification`

Choose how Inkling verifies tokens proposed by a model drafter.

- **JSON paths** `settings.inkling_draft_verification, profiles.<profile>.settings.inkling_draft_verification`
- **Command line** `--inkling-draft-verification VALUE`
- **Environment** `SP100_INKLING_DRAFT_VERIFICATION`
- **Valid values** native (default) uses target matching on Megla and rejection sampling on Strata Inkling. target matches each proposal against the ordinary target draw. rejection accepts a fixed proposal with its target probability and samples from the remaining target distribution on a miss. Megla requires sampler=strata-inkling for rejection. Prompt lookup keeps target matching and the greedy GPU paths keep their optimized verification.
- **Legacy names and notes** SCREAM_INKLING_DRAFT_VERIFICATION
- **Related settings** `inkling_drafter, sampler, sampling.seed`

### `sampler`

Choose the worker sampler implementation.

- **JSON paths** `settings.sampler, profiles.<profile>.settings.sampler`
- **Command line** `--sampler VALUE`
- **Environment** `SP100_SAMPLER`
- **Valid values** native (default) or strata-inkling. The latter requires an Inkling backend and enables Megla's configurable sampling.
- **Legacy names and notes** SCREAM_SAMPLER · INK2_STRATA_SAMPLER
- **Related settings** `backend, sampling`

### `sampling`

Set default generation sampling fields.

- **JSON paths** `settings.sampling, profiles.<profile>.settings.sampling`
- **Command line** `--sampling JSON`
- **Environment** `SP100_SAMPLING`
- **Valid values** JSON object. Individual fields support null to clear inherited values. HTTP or native protocol requests can override supported fields. Megla requires sampler=strata-inkling.
- **Legacy names and notes** SCREAM_SAMPLING · INK2_SAMPLING_DEFAULTS
- **Related settings** `sampler, sampling.temperature, sampling.seed`

### `tool_streaming`

Choose how an Inkling HTTP adapter delivers tool-call arguments.

- **JSON paths** `settings.tool_streaming, profiles.<profile>.settings.tool_streaming`
- **Command line** `--tool-streaming VALUE`
- **Environment** `SP100_TOOL_STREAMING`
- **Valid values** native (default), incremental, or buffered. Strata incremental delivery requires the staged adapter. Requests must also request streaming.
- **Legacy names and notes** SCREAM_TOOL_STREAMING · INK2_STREAM_TOOL_ARGUMENTS · SCREAM_INKLING_TOOL_STREAM
- **Related settings** `backend, mode`

### `vision_device`

Place the vision projector on the CPU or a particular NVIDIA GPU.

- **JSON paths** `settings.vision_device, profiles.<profile>.settings.vision_device`
- **Command line** `--vision-device VALUE`
- **Environment** `SP100_VISION_DEVICE`
- **Valid values** cpu, a full NVIDIA GPU UUID, or null (default, backend placement). Explicit GPU placement needs a suitable staged helper. Native Strata Inkling accepts precomputed embeddings.
- **Legacy names and notes** SCREAM_VISION_DEVICE · INK2_VISION_DEVICE
- **Related settings** `vision_residency, strata_settings.vision, server_options.mmproj, server_options.vis`

### `vision_residency`

Choose when the external vision projector loads and releases its memory.

- **JSON paths** `settings.vision_residency, profiles.<profile>.settings.vision_residency`
- **Command line** `--vision-residency VALUE`
- **Environment** `SP100_VISION_RESIDENCY`
- **Valid values** auto (shared default profile and fallback): load a GPU projector before HTTP readiness and keep it resident. Keep the backend's existing CPU lifecycle. resident: apply eager loading and residency to either device. on-demand: load for uncached images and release afterward (after vision.elastic_idle_s in Strata, default 120 seconds). Applies to HTTP projectors. A Strata model unload requested through the API releases the projector too.
- **Legacy names and notes** SCREAM_VISION_RESIDENCY · INK2_VISION_RESIDENCY
- **Related settings** `vision_device, strata_settings.vision, mode`

### `server_directory`

Override the HTTP adapter directory.

- **JSON paths** `settings.server_directory, profiles.<profile>.settings.server_directory`
- **Command line** `--server-directory VALUE`
- **Environment** `SP100_SERVER_DIRECTORY`
- **Valid values** Directory or null (default, packaged or recorded adapter path).
- **Legacy names and notes** --strata · SCREAM_SERVER_DIRECTORY
- **Related settings** `server_python, mode`

### `server_python`

Choose the HTTP adapter Python executable.

- **JSON paths** `settings.server_python, profiles.<profile>.settings.server_python`
- **Command line** `--server-python VALUE`
- **Environment** `SP100_SERVER_PYTHON`
- **Valid values** Executable path or null (default). Megla uses the data-directory virtual environment if supplied. Strata uses the launcher Python by default.
- **Legacy names and notes** SCREAM_SERVER_PYTHON
- **Related settings** `server_directory`

### `strata_config`

Import a saved Strata run configuration.

- **JSON paths** `settings.strata_config, profiles.<profile>.settings.strata_config`
- **Command line** `--strata-config VALUE`
- **Environment** `SP100_STRATA_CONFIG`
- **Valid values** Readable JSON path or null (default). Supplies the saved worker configuration and lower-priority host, port, environment, and sampling defaults.
- **Legacy names and notes** SCREAM_STRATA_CONFIG
- **Related settings** `strata_settings, backend`

### `engine_options`

Pass component-specific options to the worker.

- **JSON paths** `settings.engine_options, profiles.<profile>.settings.engine_options`
- **Command line** `--engine-options JSON`
- **Environment** `SP100_ENGINE_OPTIONS`
- **Valid values** JSON object keyed by the snake_case form of the native flags. A scalar supplies one operand, true emits a bare flag, false or null removes it, a list supplies operands, and a list of lists repeats it.
- **Legacy names and notes** SCREAM_ENGINE_OPTIONS
- **Related settings** `engine_options.<option>, backend, server_options`

### `server_options`

Pass component-specific options to the HTTP adapter.

- **JSON paths** `settings.server_options, profiles.<profile>.settings.server_options`
- **Command line** `--server-options JSON`
- **Environment** `SP100_SERVER_OPTIONS`
- **Valid values** JSON object using the same flag-value shape as engine_options. The launcher owns the listener and backend connection settings.
- **Legacy names and notes** SCREAM_SERVER_OPTIONS
- **Related settings** `server_options.<option>, mode, host, port`

### `env`

Set environment variables forwarded to the worker or adapter.

- **JSON paths** `settings.env, profiles.<profile>.settings.env`
- **Command line** `--env JSON`
- **Environment** `SP100_ENV`
- **Valid values** JSON object keyed by lowercase environment names. String, number, or boolean becomes text. Boolean becomes 1 or 0. Null clears a variable when it wins. Service-manager and launcher-owned variables can be reserved.
- **Legacy names and notes** SCREAM_ENV
- **Related settings** `env.<variable>, environment_precedence`

### `strata_settings`

Customize fields in the Strata adapter run configuration.

- **JSON paths** `settings.strata_settings, profiles.<profile>.settings.strata_settings`
- **Command line** `--strata-settings JSON`
- **Environment** `SP100_STRATA_SETTINGS`
- **Valid values** JSON object merged by key. Nested objects merge and arrays replace. exe, args, env, host, and port are launcher-owned in this map.
- **Legacy names and notes** SCREAM_STRATA_SETTINGS
- **Related settings** `strata_settings.<field>, strata_config, server_options`

## Sampling

### `sampling.temperature`

Scale the next-token distribution; 0 selects greedy decoding.

- **JSON paths** `settings.sampling.temperature, profiles.<profile>.settings.sampling.temperature`
- **Command line** `--set 'sampling.temperature=JSON'`
- **Environment** `SP100_SAMPLING__TEMPERATURE`
- **Valid values** Finite value from 0 through the maximum 32-bit float. Zero selects greedy decoding. Strata's live shared-settings endpoint accepts 0–2. Null clears the configured field.
- **Legacy names and notes** --temp · --temperature · --greedy · Engine flags --temp (Strata Inkling native) and --temperature or --greedy (Strata layer native).
- **Related settings** `sampling.top_p, sampling.top_k`

### `sampling.top_p`

Retain the highest-probability candidates covering this cumulative probability.

- **JSON paths** `settings.sampling.top_p, profiles.<profile>.settings.sampling.top_p`
- **Command line** `--set 'sampling.top_p=JSON'`
- **Environment** `SP100_SAMPLING__TOP_P`
- **Valid values** Finite fraction greater than 0 and at most 1, or null.
- **Legacy names and notes** Strata layer native --top-p.
- **Related settings** `sampling.top_k, sampling.min_p`

### `sampling.top_k`

Limit the maximum number of candidate tokens.

- **JSON paths** `settings.sampling.top_k, profiles.<profile>.settings.sampling.top_k`
- **Command line** `--set 'sampling.top_k=JSON'`
- **Environment** `SP100_SAMPLING__TOP_K`
- **Valid values** Integer 1–64 for Megla and Flash-Next or up to 128 for native Strata Inkling. Strata HTTP startup defaults accept 1–64. llama-cpp accepts 0 to disable top-k. Null clears it.
- **Legacy names and notes** Strata layer native --top-k. The native legacy flag can treat 0 as the full shortlist.
- **Related settings** `sampling.temperature, sampling.top_p`

### `sampling.min_p`

Drop candidates below this fraction of the most likely candidate's probability.

- **JSON paths** `settings.sampling.min_p, profiles.<profile>.settings.sampling.min_p`
- **Command line** `--set 'sampling.min_p=JSON'`
- **Environment** `SP100_SAMPLING__MIN_P`
- **Valid values** Finite fraction 0–1, or null. Zero disables the filter.
- **Related settings** `sampling.top_p`

### `sampling.repetition_penalty`

Rescale logits for tokens already present in the penalty history.

- **JSON paths** `settings.sampling.repetition_penalty, profiles.<profile>.settings.sampling.repetition_penalty`
- **Command line** `--set 'sampling.repetition_penalty=JSON'`
- **Environment** `SP100_SAMPLING__REPETITION_PENALTY`
- **Valid values** Finite value greater than 0, or null. 1 leaves logits unchanged.
- **Legacy names and notes** repeat_penalty in an imported Strata sampling block.
- **Related settings** `sampling.penalty_last_n`

### `sampling.frequency_penalty`

Adjust a token's score in proportion to its prior occurrences.

- **JSON paths** `settings.sampling.frequency_penalty, profiles.<profile>.settings.sampling.frequency_penalty`
- **Command line** `--set 'sampling.frequency_penalty=JSON'`
- **Environment** `SP100_SAMPLING__FREQUENCY_PENALTY`
- **Valid values** Finite value -2–2 for the shared native sampler and unified Flash-Next. Other Strata adapter startup validators may require a nonnegative value. Null clears it.
- **Related settings** `sampling.penalty_last_n, sampling.presence_penalty`

### `sampling.presence_penalty`

Adjust a token's score once if it occurs in the penalty history.

- **JSON paths** `settings.sampling.presence_penalty, profiles.<profile>.settings.sampling.presence_penalty`
- **Command line** `--set 'sampling.presence_penalty=JSON'`
- **Environment** `SP100_SAMPLING__PRESENCE_PENALTY`
- **Valid values** Finite value -2–2 for the shared native sampler and unified Flash-Next. Other Strata adapter startup validators may require a nonnegative value. Null clears it.
- **Related settings** `sampling.penalty_last_n, sampling.frequency_penalty`

### `sampling.penalty_last_n`

Set the history window for the three token penalties.

- **JSON paths** `settings.sampling.penalty_last_n, profiles.<profile>.settings.sampling.penalty_last_n`
- **Command line** `--set 'sampling.penalty_last_n=JSON'`
- **Environment** `SP100_SAMPLING__PENALTY_LAST_N`
- **Valid values** Nonnegative integer or null. Flash-Next native supports up to 4096 tokens. Backend protocol defaults apply when the value is omitted.
- **Legacy names and notes** repeat_last_n in an imported Strata sampling block.
- **Related settings** `sampling.repetition_penalty, sampling.frequency_penalty, sampling.presence_penalty`

### `sampling.seed`

Set the default seed for sampled generation.

- **JSON paths** `settings.sampling.seed, profiles.<profile>.settings.sampling.seed`
- **Command line** `--set 'sampling.seed=JSON'`
- **Environment** `SP100_SAMPLING__SEED`
- **Valid values** Unsigned 64-bit integer or null. Unified Flash accepts zero at startup. Strata's shared settings endpoint requires a positive seed. llama-cpp accepts 0 through 4294967294.
- **Legacy names and notes** Strata layer native --seed also enables sampling.
- **Related settings** `sampling.temperature`

## Worker options

### `engine_options.<option>`

Configure any option supported by the selected worker.

- **JSON paths** `settings.engine_options.<option>, profiles.<profile>.settings.engine_options.<option>`
- **Command line** `--set 'engine_options.<option>=JSON'`
- **Environment** `SP100_ENGINE_OPTIONS__<OPTION>`
- **Valid values** Use the worker flag's snake_case name and its documented operands. Worker options and ranges are specific to the backend and build. Use raw backend help or the pinned source for the complete native interface.
- **Related settings** `engine_options, backend`

### `engine_options.parallel`

Choose the maximum number of parallel Strata Inkling request slots.

- **JSON paths** `settings.engine_options.parallel, profiles.<profile>.settings.engine_options.parallel`
- **Command line** `--set 'engine_options.parallel=JSON'`
- **Environment** `SP100_ENGINE_OPTIONS__PARALLEL`
- **Valid values** Integer 1–64 on Strata Inkling. Other backends have their own batching controls.
- **Legacy names and notes** --parallel · --batch · --slots · --slots on Strata Inkling. --batch is also equivalent on that backend.
- **Related settings** `engine_options.batch`

### `engine_options.batch`

Set the worker's native batch slot count.

- **JSON paths** `settings.engine_options.batch, profiles.<profile>.settings.engine_options.batch`
- **Command line** `--set 'engine_options.batch=JSON'`
- **Environment** `SP100_ENGINE_OPTIONS__BATCH`
- **Valid values** Positive integer in the worker's supported range. On Strata Inkling use parallel for the same setting.
- **Legacy names and notes** --batch
- **Related settings** `engine_options.parallel`

### `engine_options.kv`

Choose the worker's KV-cache representation.

- **JSON paths** `settings.engine_options.kv, profiles.<profile>.settings.engine_options.kv`
- **Command line** `--set 'engine_options.kv=JSON'`
- **Environment** `SP100_ENGINE_OPTIONS__KV`
- **Valid values** Strata Inkling accepts auto, fp16, fp8, k8v8, and k8v4. f16, fp8_e4m3, i8, and q8 are accepted aliases on that backend. Other workers have their own types.
- **Legacy names and notes** --kv · --kv-dtype · --kv-dtype on Strata Inkling.
- **Related settings** `context`

### `engine_options.gpus`

Select GPU devices for the native Strata Inkling worker.

- **JSON paths** `settings.engine_options.gpus, profiles.<profile>.settings.engine_options.gpus`
- **Command line** `--set 'engine_options.gpus=JSON'`
- **Environment** `SP100_ENGINE_OPTIONS__GPUS`
- **Valid values** On Strata Inkling, use a GPU count or a comma-separated list of device ordinals. An explicit list puts the primary card first. Use devices when passing a single ordinal.
- **Legacy names and notes** --gpus · IK2_GPUS · --devices on Strata Inkling.
- **Related settings** `env.cuda_visible_devices, vision_device, engine_options.ep_split`

### `engine_options.ep_split`

Set the two-GPU Strata Inkling expert placement ratio.

- **JSON paths** `settings.engine_options.ep_split, profiles.<profile>.settings.engine_options.ep_split`
- **Command line** `--set 'engine_options.ep_split=JSON'`
- **Environment** `SP100_ENGINE_OPTIONS__EP_SPLIT`
- **Valid values** Fraction greater than 0 and less than 1. The default is 0.5. It sets the second GPU's share on the applicable expert-parallel path.
- **Legacy names and notes** --ep-split · IK2_EP_SPLIT
- **Related settings** `engine_options.gpus`

### `engine_options.rope_scale`

Set the Flash-Next split worker's rotary position scale.

- **JSON paths** `settings.engine_options.rope_scale, profiles.<profile>.settings.engine_options.rope_scale`
- **Command line** `--set 'engine_options.rope_scale=JSON'`
- **Environment** `SP100_ENGINE_OPTIONS__ROPE_SCALE`
- **Valid values** Finite number. 1 disables scaling. Values greater than 1 enable scaling. Omission uses the model's default rotary position behavior.
- **Legacy names and notes** --rope-scale · FNX_ROPE_SCALE
- **Related settings** `context`

### `engine_options.draft`

Choose the native Strata drafter.

- **JSON paths** `settings.engine_options.draft, profiles.<profile>.settings.engine_options.draft`
- **Command line** `--set 'engine_options.draft=JSON'`
- **Environment** `SP100_ENGINE_OPTIONS__DRAFT`
- **Valid values** Use off or dspark for Strata Inkling. DSpark needs compatible weights and the trained loop-pass count. For Strata Flash-Next layer split, use mtp, dflash2, or auto. To turn off model drafting in the HTTP adapter, set strata_settings.drafting to off.
- **Legacy names and notes** --draft
- **Related settings** `num_passes, engine_options.draft_beam, engine_options.draft_model, engine_options.draft_fallback, strata_settings.drafting`

### `engine_options.draft_model`

Select the separate Strata Flash-Next DFlash 2 weights.

- **JSON paths** `settings.engine_options.draft_model, profiles.<profile>.settings.engine_options.draft_model`
- **Command line** `--set 'engine_options.draft_model=JSON'`
- **Environment** `SP100_ENGINE_OPTIONS__DRAFT_MODEL`
- **Valid values** Path to a compatible Strata DF2P pack. Use the Flash-Next drafter with Flash-Next target weights.
- **Legacy names and notes** --draft-model
- **Related settings** `engine_options.draft, engine_options.mtp_draft_vocab`

### `engine_options.draft_fallback`

Choose whether a named Strata DFlash 2 launch can fall back to MTP.

- **JSON paths** `settings.engine_options.draft_fallback, profiles.<profile>.settings.engine_options.draft_fallback`
- **Command line** `--set 'engine_options.draft_fallback=JSON'`
- **Environment** `SP100_ENGINE_OPTIONS__DRAFT_FALLBACK`
- **Valid values** none or mtp for Strata Flash-Next layer split. none, the default with a named dflash2 launch, starts DFlash 2 alone. mtp also requires compatible MTP weights.
- **Legacy names and notes** --draft-fallback
- **Related settings** `engine_options.draft, engine_options.mtp, engine_options.draft_model`

### `engine_options.draft_conf`

Set the confidence cutoff for the Strata Flash-Next DFlash 2 verification window.

- **JSON paths** `settings.engine_options.draft_conf, profiles.<profile>.settings.engine_options.draft_conf`
- **Command line** `--set 'engine_options.draft_conf=JSON'`
- **Environment** `SP100_ENGINE_OPTIONS__DRAFT_CONF`
- **Valid values** Number from 0 to 1. A positive value bounds the window using joint draft confidence. Zero disables this cutoff. The adapter can supply a value for the selected pack.
- **Legacy names and notes** --draft-conf
- **Related settings** `engine_options.draft_model, engine_options.spec`

### `engine_options.mtp_draft_vocab`

Supply the target vocabulary subset used by the Strata Flash-Next draft head.

- **JSON paths** `settings.engine_options.mtp_draft_vocab, profiles.<profile>.settings.engine_options.mtp_draft_vocab`
- **Command line** `--set 'engine_options.mtp_draft_vocab=JSON'`
- **Environment** `SP100_ENGINE_OPTIONS__MTP_DRAFT_VOCAB`
- **Valid values** Path to a compatible draft-vocabulary file. A DFlash 2 launch can use it with or without the MTP layer loaded.
- **Legacy names and notes** --mtp-draft-vocab
- **Related settings** `engine_options.draft_model, engine_options.mtp`

### `engine_options.draft_beam`

Set the Strata Inkling DSpark draft beam width.

- **JSON paths** `settings.engine_options.draft_beam, profiles.<profile>.settings.engine_options.draft_beam`
- **Command line** `--set 'engine_options.draft_beam=JSON'`
- **Environment** `SP100_ENGINE_OPTIONS__DRAFT_BEAM`
- **Valid values** Integer 1–8 on the staged adapter's DSpark planner. Requires compatible drafting.
- **Legacy names and notes** --draft-beam · STRATA_INK_SPEC_BEAM
- **Related settings** `engine_options.draft`

### `engine_options.draft_cost`

Set the Strata Inkling draft search cost parameter.

- **JSON paths** `settings.engine_options.draft_cost, profiles.<profile>.settings.engine_options.draft_cost`
- **Command line** `--set 'engine_options.draft_cost=JSON'`
- **Environment** `SP100_ENGINE_OPTIONS__DRAFT_COST`
- **Valid values** Finite numeric share of the verify-step cost model. The Strata Inkling backend default is 4.2.
- **Legacy names and notes** --draft-cost · STRATA_INK_SPEC_COST
- **Related settings** `engine_options.draft`

### `engine_options.draft_plain`

Choose the Strata Inkling plain DSpark path.

- **JSON paths** `settings.engine_options.draft_plain, profiles.<profile>.settings.engine_options.draft_plain`
- **Command line** `--set 'engine_options.draft_plain=JSON'`
- **Environment** `SP100_ENGINE_OPTIONS__DRAFT_PLAIN`
- **Valid values** Numeric threshold. A positive value enables fallback to a plain token when verification is too expensive. A value of 1.0 represents break-even.
- **Legacy names and notes** --draft-plain · STRATA_INK_SPEC_PLAIN
- **Related settings** `engine_options.draft`

### `engine_options.mtp`

Supply Megla Inkling or Flash-Next draft weights.

- **JSON paths** `settings.engine_options.mtp, profiles.<profile>.settings.engine_options.mtp`
- **Command line** `--set 'engine_options.mtp=JSON'`
- **Environment** `SP100_ENGINE_OPTIONS__MTP`
- **Valid values** Megla accepts a compatible DSpark or converted DFlash 2 GGUF when inkling_drafter is auto. Flash-Next split accepts its prepared MTP directory, required when spec is above zero. Null clears inherited weights.
- **Legacy names and notes** --mtp
- **Related settings** `data_dir, num_passes, engine_options.spec`

### `engine_options.spec`

Set speculative draft depth for Flash-Next.

- **JSON paths** `settings.engine_options.spec, profiles.<profile>.settings.engine_options.spec`
- **Command line** `--set 'engine_options.spec=JSON'`
- **Environment** `SP100_ENGINE_OPTIONS__SPEC`
- **Valid values** Nonnegative integer supported by the worker. Zero disables MTP drafting on the split worker.
- **Legacy names and notes** --spec
- **Related settings** `engine_options.mtp, engine_options.lookup`

### `engine_options.lookup`

Set the prompt-lookup draft window.

- **JSON paths** `settings.engine_options.lookup, profiles.<profile>.settings.engine_options.lookup`
- **Command line** `--set 'engine_options.lookup=JSON'`
- **Environment** `SP100_ENGINE_OPTIONS__LOOKUP`
- **Valid values** Strata Inkling permits 0–7, with zero disabling it. The Flash-Next split worker also supports disabling prompt lookup with zero.
- **Legacy names and notes** --lookup
- **Related settings** `engine_options.draft, engine_options.spec, engine_options.suffix_draft, env.ink2_oa_lookup`

### `engine_options.suffix_draft`

Set the minimum matching suffix for Flash-Next layer-split prompt lookup.

- **JSON paths** `settings.engine_options.suffix_draft, profiles.<profile>.settings.engine_options.suffix_draft`
- **Command line** `--set 'engine_options.suffix_draft=JSON'`
- **Environment** `SP100_ENGINE_OPTIONS__SUFFIX_DRAFT`
- **Valid values** 0 disables independent suffix drafts. A positive token count uses a minimum of 3. The native default is 3.
- **Legacy names and notes** --suffix-draft
- **Related settings** `engine_options.spec, engine_options.lookup_max_t, engine_options.lookup_chain`

### `engine_options.lookup_max_t`

Set the extended verification window for Flash-Next layer-split prompt lookup.

- **JSON paths** `settings.engine_options.lookup_max_t, profiles.<profile>.settings.engine_options.lookup_max_t`
- **Command line** `--set 'engine_options.lookup_max_t=JSON'`
- **Environment** `SP100_ENGINE_OPTIONS__LOOKUP_MAX_T`
- **Valid values** A nonnegative integer through 16, subject to the worker's compiled limits and active GDN mode. 0 disables the extended window. Omission uses the backend's device- and mode-dependent default.
- **Legacy names and notes** --lookup-max-t
- **Related settings** `engine_options.suffix_draft, engine_options.lookup_sizes`

### `engine_options.lookup_sizes`

Choose the additional Flash-Next layer-split lookup window sizes to prepare.

- **JSON paths** `settings.engine_options.lookup_sizes, profiles.<profile>.settings.engine_options.lookup_sizes`
- **Command line** `--set 'engine_options.lookup_sizes=JSON'`
- **Environment** `SP100_ENGINE_OPTIONS__LOOKUP_SIZES`
- **Valid values** A comma-separated string of integers within the lookup cap and above the MTP window. The default uses the MTP window plus one and two, and the lookup cap where supported.
- **Legacy names and notes** --lookup-sizes
- **Related settings** `engine_options.lookup_max_t, engine_options.spec`

### `engine_options.lookup_chain`

Extend Flash-Next layer-split MTP proposals with prompt lookup.

- **JSON paths** `settings.engine_options.lookup_chain, profiles.<profile>.settings.engine_options.lookup_chain`
- **Command line** `--set 'engine_options.lookup_chain=JSON'`
- **Environment** `SP100_ENGINE_OPTIONS__LOOKUP_CHAIN`
- **Valid values** 0–7 continuation tokens. The default 0 disables chaining. The active verification window bounds the result.
- **Legacy names and notes** --lookup-chain
- **Related settings** `engine_options.lookup_chain_min, engine_options.suffix_draft`

### `engine_options.lookup_chain_min`

Set the minimum suffix match when extending an MTP proposal with prompt lookup.

- **JSON paths** `settings.engine_options.lookup_chain_min, profiles.<profile>.settings.engine_options.lookup_chain_min`
- **Command line** `--set 'engine_options.lookup_chain_min=JSON'`
- **Environment** `SP100_ENGINE_OPTIONS__LOOKUP_CHAIN_MIN`
- **Valid values** At least 3 matching tokens, including tokens from the proposal. The native default is 3.
- **Legacy names and notes** --lookup-chain-min
- **Related settings** `engine_options.lookup_chain`

### `engine_options.repetition_guard`

Enable or disable the Inkling native repetition check.

- **JSON paths** `settings.engine_options.repetition_guard, profiles.<profile>.settings.engine_options.repetition_guard`
- **Command line** `--set 'engine_options.repetition_guard=JSON'`
- **Environment** `SP100_ENGINE_OPTIONS__REPETITION_GUARD`
- **Valid values** on or off. Omission uses the backend's mode default. Strata serving enables it by default. Megla leaves it off by default.
- **Legacy names and notes** --repetition-guard · --no-anti-loop · --no-anti-loop on Strata Inkling disables the guard.
- **Related settings** `tool_streaming`

### `engine_options.devices`

Select one or more explicit Strata Inkling device ordinals.

- **JSON paths** `settings.engine_options.devices, profiles.<profile>.settings.engine_options.devices`
- **Command line** `--set 'engine_options.devices=JSON'`
- **Environment** `SP100_ENGINE_OPTIONS__DEVICES`
- **Valid values** One ordinal or a comma-separated list in the worker's CUDA visibility. The first is primary.
- **Legacy names and notes** --devices · IK2_GPUS
- **Related settings** `engine_options.gpus, env.cuda_visible_devices`

### `engine_options.layer_split`

Control which layers are assigned to each GPU in a layer-split worker.

- **JSON paths** `settings.engine_options.layer_split, profiles.<profile>.settings.engine_options.layer_split`
- **Command line** `--set 'engine_options.layer_split=JSON'`
- **Environment** `SP100_ENGINE_OPTIONS__LAYER_SPLIT`
- **Valid values** auto or a worker-supported list of starting layers. The Flash-Next split worker splits each layer across its cards and does not use the operand.
- **Legacy names and notes** --layer-split
- **Related settings** `engine_options.gpus, strata_settings.layer_split`

### `engine_options.vram_reserve_mib`

Reserve GPU memory for other applications or helpers.

- **JSON paths** `settings.engine_options.vram_reserve_mib, profiles.<profile>.settings.engine_options.vram_reserve_mib`
- **Command line** `--set 'engine_options.vram_reserve_mib=JSON'`
- **Environment** `SP100_ENGINE_OPTIONS__VRAM_RESERVE_MIB`
- **Valid values** Nonnegative integer in MiB on supported workers. Hardware planning and worker defaults apply when omitted.
- **Legacy names and notes** --vram-reserve-mib
- **Related settings** `vision_device, server_options.min_free_vram_mib`

### `engine_options.kv_offload`

Select the Strata Inkling KV offload policy.

- **JSON paths** `settings.engine_options.kv_offload, profiles.<profile>.settings.engine_options.kv_offload`
- **Command line** `--set 'engine_options.kv_offload=JSON'`
- **Environment** `SP100_ENGINE_OPTIONS__KV_OFFLOAD`
- **Valid values** auto, on, or off. Worker capabilities and selected compute platform apply.
- **Legacy names and notes** --kv-offload
- **Related settings** `engine_options.kv, context`

### `engine_options.draft_vocab`

Select the vocabulary remapping file used by a draft worker.

- **JSON paths** `settings.engine_options.draft_vocab, profiles.<profile>.settings.engine_options.draft_vocab`
- **Command line** `--set 'engine_options.draft_vocab=JSON'`
- **Environment** `SP100_ENGINE_OPTIONS__DRAFT_VOCAB`
- **Valid values** Readable compatible vocabulary file. Megla can supply its bundled mapping for a conventional launch.
- **Legacy names and notes** --draft-vocab
- **Related settings** `engine_options.mtp`

### `engine_options.dspark`

Point Strata Inkling at DSpark weights.

- **JSON paths** `settings.engine_options.dspark, profiles.<profile>.settings.engine_options.dspark`
- **Command line** `--set 'engine_options.dspark=JSON'`
- **Environment** `SP100_ENGINE_OPTIONS__DSPARK`
- **Valid values** Readable compatible drafter path. Requires matching Inkling weights and trained loop-pass count.
- **Legacy names and notes** --dspark
- **Related settings** `engine_options.draft, num_passes`

## Server options

### `server_options.<option>`

Configure any option supported by the selected HTTP adapter.

- **JSON paths** `settings.server_options.<option>, profiles.<profile>.settings.server_options.<option>`
- **Command line** `--set 'server_options.<option>=JSON'`
- **Environment** `SP100_SERVER_OPTIONS__<OPTION>`
- **Valid values** Use the adapter flag's snake_case name and its documented operands. Launcher-owned flags cannot be replaced. Use the adapter's help or source for additional options.
- **Related settings** `server_options, server_directory`

### `server_options.lazy`

Start the Strata listener before loading the worker.

- **JSON paths** `settings.server_options.lazy, profiles.<profile>.settings.server_options.lazy`
- **Command line** `--set 'server_options.lazy=JSON'`
- **Environment** `SP100_SERVER_OPTIONS__LAZY`
- **Valid values** Boolean flag. true defers the first load to an inference or explicit load request.
- **Legacy names and notes** --lazy
- **Related settings** `strata_settings.lazy_load, mode`

### `server_options.mmproj`

Select a Megla image projector file.

- **JSON paths** `settings.server_options.mmproj, profiles.<profile>.settings.server_options.mmproj`
- **Command line** `--set 'server_options.mmproj=JSON'`
- **Environment** `SP100_SERVER_OPTIONS__MMPROJ`
- **Valid values** Readable projector model path. Requires the companion helper and a vision-enabled launch.
- **Legacy names and notes** --mmproj
- **Related settings** `server_options.vis, vision_device`

### `server_options.vis`

Select a Megla projector helper executable.

- **JSON paths** `settings.server_options.vis, profiles.<profile>.settings.server_options.vis`
- **Command line** `--set 'server_options.vis=JSON'`
- **Environment** `SP100_SERVER_OPTIONS__VIS`
- **Valid values** Executable path. Must match the requested CPU or CUDA placement.
- **Legacy names and notes** --vis
- **Related settings** `server_options.mmproj, vision_device`

### `server_options.alias`

Set the model identifier advertised by Megla or llama-server.

- **JSON paths** `settings.server_options.alias, profiles.<profile>.settings.server_options.alias`
- **Command line** `--set 'server_options.alias=JSON'`
- **Environment** `SP100_SERVER_OPTIONS__ALIAS`
- **Valid values** Nonempty identifier. Managed clients must request the exact registered model alias.
- **Legacy names and notes** --alias
- **Related settings** `model, mode`

### `server_options.max_queue`

Limit the Strata HTTP request queue.

- **JSON paths** `settings.server_options.max_queue, profiles.<profile>.settings.server_options.max_queue`
- **Command line** `--set 'server_options.max_queue=JSON'`
- **Environment** `SP100_SERVER_OPTIONS__MAX_QUEUE`
- **Valid values** Integer from 0 through 4096. Zero rejects a request that would have to wait for a slot. Omit it for the adapter default.
- **Legacy names and notes** --max-queue
- **Related settings** `server_options.queue_timeout`

### `server_options.queue_timeout`

Limit time spent waiting in the Strata HTTP request queue.

- **JSON paths** `settings.server_options.queue_timeout, profiles.<profile>.settings.server_options.queue_timeout`
- **Command line** `--set 'server_options.queue_timeout=JSON'`
- **Environment** `SP100_SERVER_OPTIONS__QUEUE_TIMEOUT`
- **Valid values** Finite seconds from 0.1 through 600. Requires max_queue to be set. Omit it to leave the deadline disabled.
- **Legacy names and notes** --queue-timeout
- **Related settings** `server_options.max_queue`

### `server_options.api_key`

Require a bearer or x-api-key credential for the Strata HTTP API.

- **JSON paths** `settings.server_options.api_key, profiles.<profile>.settings.server_options.api_key`
- **Command line** `--set 'server_options.api_key=JSON'`
- **Environment** `SP100_SERVER_OPTIONS__API_KEY`
- **Valid values** One nonempty secret, or multiple comma-separated secrets. Use a private configuration source.
- **Legacy names and notes** --api-key
- **Related settings** `env.strata_api_key, host`

### `server_options.api_key_file`

Read llama-server API bearer keys from a file.

- **JSON paths** `settings.server_options.api_key_file, profiles.<profile>.settings.server_options.api_key_file`
- **Command line** `--set 'server_options.api_key_file=JSON'`
- **Environment** `SP100_SERVER_OPTIONS__API_KEY_FILE`
- **Valid values** Readable file path. llama-server expects one key per line. Keep the file private and use the service credential path for managed launches.
- **Related settings** `llama_server, host`

### `server_options.api_monitor`

Enable Strata's in-memory HTTP request monitor.

- **JSON paths** `settings.server_options.api_monitor, profiles.<profile>.settings.server_options.api_monitor`
- **Command line** `--set 'server_options.api_monitor=JSON'`
- **Environment** `SP100_SERVER_OPTIONS__API_MONITOR`
- **Valid values** Boolean flag, off by default. It retains recent request prompts and replies.
- **Legacy names and notes** --api-monitor
- **Related settings** `server_options.api_key`

### `server_options.batch_groups`

Choose the number of Strata pipeline batch groups.

- **JSON paths** `settings.server_options.batch_groups, profiles.<profile>.settings.server_options.batch_groups`
- **Command line** `--set 'server_options.batch_groups=JSON'`
- **Environment** `SP100_SERVER_OPTIONS__BATCH_GROUPS`
- **Valid values** auto or a positive integer.
- **Legacy names and notes** --batch-groups
- **Related settings** `server_options.batch_telemetry`

### `server_options.batch_telemetry`

Enable low-rate Strata decode-window telemetry.

- **JSON paths** `settings.server_options.batch_telemetry, profiles.<profile>.settings.server_options.batch_telemetry`
- **Command line** `--set 'server_options.batch_telemetry=JSON'`
- **Environment** `SP100_SERVER_OPTIONS__BATCH_TELEMETRY`
- **Valid values** Boolean flag. Opt in only when collecting batch telemetry.
- **Legacy names and notes** --batch-telemetry
- **Related settings** `server_options.no_batch_telemetry`

### `server_options.before_load`

Run a command before loading the Strata worker.

- **JSON paths** `settings.server_options.before_load, profiles.<profile>.settings.server_options.before_load`
- **Command line** `--set 'server_options.before_load=JSON'`
- **Environment** `SP100_SERVER_OPTIONS__BEFORE_LOAD`
- **Valid values** Command string. Supply a string or an argument array through the run file.
- **Legacy names and notes** --before-load
- **Related settings** `server_options.offline, server_options.lazy`

### `server_options.fit_max_tokens`

Clamp the requested output budget to the available context.

- **JSON paths** `settings.server_options.fit_max_tokens, profiles.<profile>.settings.server_options.fit_max_tokens`
- **Command line** `--set 'server_options.fit_max_tokens=JSON'`
- **Environment** `SP100_SERVER_OPTIONS__FIT_MAX_TOKENS`
- **Valid values** Boolean flag. The Strata adapter normally enables this behavior.
- **Legacy names and notes** --fit-max-tokens
- **Related settings** `server_options.no_fit_max_tokens`

### `server_options.gguf_py`

Locate the GGUF Python helpers used by the Megla adapter.

- **JSON paths** `settings.server_options.gguf_py, profiles.<profile>.settings.server_options.gguf_py`
- **Command line** `--set 'server_options.gguf_py=JSON'`
- **Environment** `SP100_SERVER_OPTIONS__GGUF_PY`
- **Valid values** Directory containing compatible GGUF Python modules.
- **Legacy names and notes** --gguf-py
- **Related settings** `server_options.tokenizer`

### `server_options.idle_unload`

Unload the Strata worker after inactivity.

- **JSON paths** `settings.server_options.idle_unload, profiles.<profile>.settings.server_options.idle_unload`
- **Command line** `--set 'server_options.idle_unload=JSON'`
- **Environment** `SP100_SERVER_OPTIONS__IDLE_UNLOAD`
- **Valid values** Duration in seconds. Omission uses the run file, and zero disables the timer.
- **Legacy names and notes** --idle-unload
- **Related settings** `server_options.lazy, server_options.min_free_vram_mib`

### `server_options.mcp_config`

Load client-tool definitions into the Strata web application.

- **JSON paths** `settings.server_options.mcp_config, profiles.<profile>.settings.server_options.mcp_config`
- **Command line** `--set 'server_options.mcp_config=JSON'`
- **Environment** `SP100_SERVER_OPTIONS__MCP_CONFIG`
- **Valid values** Path to a JSON file containing an mcpServers object. Strict offline mode excludes MCP subprocesses.
- **Legacy names and notes** --mcp-config
- **Related settings** `server_options.offline`

### `server_options.min_free_vram_mib`

Require free GPU memory before reloading the Strata worker.

- **JSON paths** `settings.server_options.min_free_vram_mib, profiles.<profile>.settings.server_options.min_free_vram_mib`
- **Command line** `--set 'server_options.min_free_vram_mib=JSON'`
- **Environment** `SP100_SERVER_OPTIONS__MIN_FREE_VRAM_MIB`
- **Valid values** Nonnegative integer in MiB. Zero leaves the gate disabled.
- **Legacy names and notes** --min-free-vram-mib
- **Related settings** `server_options.lazy, server_options.idle_unload`

### `server_options.no_api_key`

Select the Strata adapter's explicit unauthenticated mode.

- **JSON paths** `settings.server_options.no_api_key, profiles.<profile>.settings.server_options.no_api_key`
- **Command line** `--set 'server_options.no_api_key=JSON'`
- **Environment** `SP100_SERVER_OPTIONS__NO_API_KEY`
- **Valid values** Boolean flag. Anyone who can reach the listener can use it in this mode.
- **Legacy names and notes** --no-api-key
- **Related settings** `server_options.api_key`

### `server_options.no_batch_telemetry`

Disable Strata batch telemetry.

- **JSON paths** `settings.server_options.no_batch_telemetry, profiles.<profile>.settings.server_options.no_batch_telemetry`
- **Command line** `--set 'server_options.no_batch_telemetry=JSON'`
- **Environment** `SP100_SERVER_OPTIONS__NO_BATCH_TELEMETRY`
- **Valid values** Boolean flag. Use it to override a telemetry-enabled setting.
- **Legacy names and notes** --no-batch-telemetry
- **Related settings** `server_options.batch_telemetry`

### `server_options.no_fit_max_tokens`

Reject requests that exceed the available context instead of clamping them.

- **JSON paths** `settings.server_options.no_fit_max_tokens, profiles.<profile>.settings.server_options.no_fit_max_tokens`
- **Command line** `--set 'server_options.no_fit_max_tokens=JSON'`
- **Environment** `SP100_SERVER_OPTIONS__NO_FIT_MAX_TOKENS`
- **Valid values** Boolean flag. A prompt that alone exceeds context is always rejected.
- **Legacy names and notes** --no-fit-max-tokens
- **Related settings** `server_options.fit_max_tokens`

### `server_options.offline`

Enable Strata's strict offline serving policy.

- **JSON paths** `settings.server_options.offline, profiles.<profile>.settings.server_options.offline`
- **Command line** `--set 'server_options.offline=JSON'`
- **Environment** `SP100_SERVER_OPTIONS__OFFLINE`
- **Valid values** Boolean flag. It restricts external image fetches and disallows tool subprocesses and before-load hooks.
- **Legacy names and notes** --offline
- **Related settings** `server_options.mcp_config, server_options.before_load`

### `server_options.open`

Open the Strata web application when the adapter is ready.

- **JSON paths** `settings.server_options.open, profiles.<profile>.settings.server_options.open`
- **Command line** `--set 'server_options.open=JSON'`
- **Environment** `SP100_SERVER_OPTIONS__OPEN`
- **Valid values** Boolean flag. Omission uses the adapter's run settings.
- **Legacy names and notes** --open
- **Related settings** `server_options.ready_file`

### `server_options.ready_file`

Write the Strata instance record after listener startup.

- **JSON paths** `settings.server_options.ready_file, profiles.<profile>.settings.server_options.ready_file`
- **Command line** `--set 'server_options.ready_file=JSON'`
- **Environment** `SP100_SERVER_OPTIONS__READY_FILE`
- **Valid values** Writable path. The record includes bound port and model state.
- **Legacy names and notes** --ready-file
- **Related settings** `server_options.lazy`

### `server_options.replicas`

Divide available Strata GPUs among multiple workers.

- **JSON paths** `settings.server_options.replicas, profiles.<profile>.settings.server_options.replicas`
- **Command line** `--set 'server_options.replicas=JSON'`
- **Environment** `SP100_SERVER_OPTIONS__REPLICAS`
- **Valid values** Integer count accepted by the adapter. For explicit GPU groups, use the run-file replicas array.
- **Legacy names and notes** --replicas
- **Related settings** `server_options.batch_groups, server_options.parallel`

### `server_options.shutdown_timeout`

Set the Strata graceful-drain deadline.

- **JSON paths** `settings.server_options.shutdown_timeout, profiles.<profile>.settings.server_options.shutdown_timeout`
- **Command line** `--set 'server_options.shutdown_timeout=JSON'`
- **Environment** `SP100_SERVER_OPTIONS__SHUTDOWN_TIMEOUT`
- **Valid values** Finite number of seconds from 0 through 300. Omission uses the adapter's normal shutdown behavior.
- **Legacy names and notes** --shutdown-timeout

### `server_options.slot_save_path`

Enable Strata conversation saves and restores through the slots API.

- **JSON paths** `settings.server_options.slot_save_path, profiles.<profile>.settings.server_options.slot_save_path`
- **Command line** `--set 'server_options.slot_save_path=JSON'`
- **Environment** `SP100_SERVER_OPTIONS__SLOT_SAVE_PATH`
- **Valid values** Directory path for saved slot state.
- **Legacy names and notes** --slot-save-path

### `server_options.split_serve`

Use separate Strata workers for prompt processing and decoding.

- **JSON paths** `settings.server_options.split_serve, profiles.<profile>.settings.server_options.split_serve`
- **Command line** `--set 'server_options.split_serve=JSON'`
- **Environment** `SP100_SERVER_OPTIONS__SPLIT_SERVE`
- **Valid values** Two comma-separated GPU ordinals, PREFILL,DECODE, in an adapter configuration that supports this mode.
- **Legacy names and notes** --split-serve
- **Related settings** `server_options.replicas`

### `server_options.strict_model`

Require the requested model name to match the loaded model or its alias.

- **JSON paths** `settings.server_options.strict_model, profiles.<profile>.settings.server_options.strict_model`
- **Command line** `--set 'server_options.strict_model=JSON'`
- **Environment** `SP100_SERVER_OPTIONS__STRICT_MODEL`
- **Valid values** Boolean flag. Strata run files can also enable strict_model.
- **Legacy names and notes** --strict-model
- **Related settings** `server_options.alias`

### `server_options.tok`

Select the persistent Megla tokenizer helper.

- **JSON paths** `settings.server_options.tok, profiles.<profile>.settings.server_options.tok`
- **Command line** `--set 'server_options.tok=JSON'`
- **Environment** `SP100_SERVER_OPTIONS__TOK`
- **Valid values** Path to the compatible executable. Omit it to use the launcher's packaged choice.
- **Legacy names and notes** --tok
- **Related settings** `server_options.tokenizer`

### `server_options.tokenizer`

Specify the HTTP adapter's tokenizer.

- **JSON paths** `settings.server_options.tokenizer, profiles.<profile>.settings.server_options.tokenizer`
- **Command line** `--set 'server_options.tokenizer=JSON'`
- **Environment** `SP100_SERVER_OPTIONS__TOKENIZER`
- **Valid values** Megla accepts a tokenizer executable. Strata's native adapter flag uses a tokenizer directory; configured Strata serving supplies it through strata_settings.tokenizer.
- **Legacy names and notes** --tokenizer
- **Related settings** `server_options.tok, server_options.gguf_py`

### `server_options.parallel`

Request a Strata HTTP slot count without editing the imported run.

- **JSON paths** `settings.server_options.parallel, profiles.<profile>.settings.server_options.parallel`
- **Command line** `--set 'server_options.parallel=JSON'`
- **Environment** `SP100_SERVER_OPTIONS__PARALLEL`
- **Valid values** Integer from 1 through 1024, subject to the worker limit. An explicit batch or slots flag in the saved worker args conflicts with this option.
- **Legacy names and notes** --parallel when passed to the Strata adapter directly. In configured mode use server_options to identify the adapter.
- **Related settings** `server_options.batch_groups`

### `server_options.gpu`

Select GPU ordinals for the Strata adapter.

- **JSON paths** `settings.server_options.gpu, profiles.<profile>.settings.server_options.gpu`
- **Command line** `--set 'server_options.gpu=JSON'`
- **Environment** `SP100_SERVER_OPTIONS__GPU`
- **Valid values** Comma-separated GPU identifiers understood by the adapter. Use the worker option map for GPU flags with worker-specific syntax.
- **Legacy names and notes** --gpu · --gpu when passed to the Strata adapter directly. In configured mode use server_options to identify the adapter.
- **Related settings** `server_options.replicas`

## Worker and server environment

### `env.<variable>`

Configure any supported worker or adapter environment variable.

- **JSON paths** `settings.env.<variable>, profiles.<profile>.settings.env.<variable>`
- **Command line** `--set 'env.<variable>=JSON'`
- **Environment** `SP100_ENV__<VARIABLE>`
- **Valid values** Use the variable name in lowercase in JSON and uppercase after ENV__. The selected component defines the interpretation and range.
- **Related settings** `env, environment_prefix, legacy_names`

### `env.strata_api_key`

Supply the Strata API credential through the service process environment.

- **JSON paths** `settings.env.strata_api_key, profiles.<profile>.settings.env.strata_api_key`
- **Command line** `--set 'env.strata_api_key=JSON'`
- **Environment** `SP100_ENV__STRATA_API_KEY`
- **Valid values** Nonempty secret. An existing service-manager credential remains recognized.
- **Legacy names and notes** STRATA_API_KEY
- **Related settings** `server_options.api_key`

### `env.cuda_visible_devices`

Limit and order CUDA devices visible to the text worker.

- **JSON paths** `settings.env.cuda_visible_devices, profiles.<profile>.settings.env.cuda_visible_devices`
- **Command line** `--set 'env.cuda_visible_devices=JSON'`
- **Environment** `SP100_ENV__CUDA_VISIBLE_DEVICES`
- **Valid values** CUDA visibility list of ordinals or UUIDs, or empty text to hide all devices. Separate projector placement has its own visibility.
- **Legacy names and notes** CUDA_VISIBLE_DEVICES
- **Related settings** `engine_options.gpus, vision_device`

### `env.ink2_1c_plan`

Select the Megla one-card expert priority file.

- **JSON paths** `settings.env.ink2_1c_plan, profiles.<profile>.settings.env.ink2_1c_plan`
- **Command line** `--set 'env.ink2_1c_plan=JSON'`
- **Environment** `SP100_ENV__INK2_1C_PLAN`
- **Valid values** Path to a text file containing a layer number and expert number per line. The one-card layout defaults to the shipped Inkling expert plan.
- **Legacy names and notes** INK2_1C_PLAN
- **Related settings** `inkling_cards, env.ink2_1c_cache_mb`

### `env.ink2_1c_cache_mb`

Set the Megla one-card VRAM cache for experts backed by system RAM.

- **JSON paths** `settings.env.ink2_1c_cache_mb, profiles.<profile>.settings.env.ink2_1c_cache_mb`
- **Command line** `--set 'env.ink2_1c_cache_mb=JSON'`
- **Environment** `SP100_ENV__INK2_1C_CACHE_MB`
- **Valid values** Nonnegative integer MiB. The one-card launcher default is 1536, subject to available VRAM.
- **Legacy names and notes** INK2_1C_CACHE_MB
- **Related settings** `inkling_cards, env.ink2_1c_margin_mb, env.ink2_1c_share`

### `env.ink2_1c_margin_mb`

Set the VRAM headroom used by Megla expert placement.

- **JSON paths** `settings.env.ink2_1c_margin_mb, profiles.<profile>.settings.env.ink2_1c_margin_mb`
- **Command line** `--set 'env.ink2_1c_margin_mb=JSON'`
- **Environment** `SP100_ENV__INK2_1C_MARGIN_MB`
- **Valid values** Nonnegative integer MiB. The one-card launcher default is 150.
- **Legacy names and notes** INK2_1C_MARGIN_MB
- **Related settings** `inkling_cards, env.ink2_1c_cache_mb, env.ink2_1c_scratch_mb`

### `env.ink2_1c_share`

Let the one-card expert cache use available prefill buffers.

- **JSON paths** `settings.env.ink2_1c_share, profiles.<profile>.settings.env.ink2_1c_share`
- **Command line** `--set 'env.ink2_1c_share=JSON'`
- **Environment** `SP100_ENV__INK2_1C_SHARE`
- **Valid values** 0 or 1. The one-card launcher default is 1.
- **Legacy names and notes** INK2_1C_SHARE
- **Related settings** `inkling_cards, env.ink2_1c_cache_mb`

### `env.ink2_1c_scratch_mb`

Set extra GPU workspace for system-RAM experts in the one-card layout.

- **JSON paths** `settings.env.ink2_1c_scratch_mb, profiles.<profile>.settings.env.ink2_1c_scratch_mb`
- **Command line** `--set 'env.ink2_1c_scratch_mb=JSON'`
- **Environment** `SP100_ENV__INK2_1C_SCRATCH_MB`
- **Valid values** Nonnegative integer MiB. The one-card launcher default is 0.
- **Legacy names and notes** INK2_1C_SCRATCH_MB
- **Related settings** `inkling_cards, env.ink2_1c_margin_mb`

### `env.ink2_1c_q8_fp4`

Requantize the last four layers' Q8 experts to NVFP4 on load.

- **JSON paths** `settings.env.ink2_1c_q8_fp4, profiles.<profile>.settings.env.ink2_1c_q8_fp4`
- **Command line** `--set 'env.ink2_1c_q8_fp4=JSON'`
- **Environment** `SP100_ENV__INK2_1C_Q8_FP4`
- **Valid values** 0 or 1. The worker defaults to 0. This option changes model output. With legacy names enabled for the one-card layout, INK2_LOSSY=1 selects the same behavior.
- **Legacy names and notes** INK2_1C_Q8_FP4 · INK2_LOSSY
- **Related settings** `inkling_cards, env.ink2_1c_plan`

### `env.ink2_ckpt_mb`

Set Megla's checkpoint memory budget.

- **JSON paths** `settings.env.ink2_ckpt_mb, profiles.<profile>.settings.env.ink2_ckpt_mb`
- **Command line** `--set 'env.ink2_ckpt_mb=JSON'`
- **Environment** `SP100_ENV__INK2_CKPT_MB`
- **Valid values** Integer MiB. Megla's checkpoint engine controls its upper bound and eviction policy.
- **Legacy names and notes** INK2_CKPT_MB
- **Related settings** `env.ink2_park_mb, context`

### `env.ink2_park_mb`

Set Megla's parked-conversation memory budget.

- **JSON paths** `settings.env.ink2_park_mb, profiles.<profile>.settings.env.ink2_park_mb`
- **Command line** `--set 'env.ink2_park_mb=JSON'`
- **Environment** `SP100_ENV__INK2_PARK_MB`
- **Valid values** Integer MiB. The worker uses this budget when parking conversation state.
- **Legacy names and notes** INK2_PARK_MB
- **Related settings** `env.ink2_ckpt_mb`

### `env.ink2_vision_timeout_seconds`

Set the Megla per-image deadline across queueing, initialization, and encoding.

- **JSON paths** `settings.env.ink2_vision_timeout_seconds, profiles.<profile>.settings.env.ink2_vision_timeout_seconds`
- **Command line** `--set 'env.ink2_vision_timeout_seconds=JSON'`
- **Environment** `SP100_ENV__INK2_VISION_TIMEOUT_SECONDS`
- **Valid values** Nonnegative seconds. Default 0 leaves it disabled.
- **Legacy names and notes** INK2_VISION_TIMEOUT_SECONDS
- **Related settings** `vision_device, server_options.vis`

### `env.ink2_oa_lookup`

Set Megla HTTP's default prompt-lookup window.

- **JSON paths** `settings.env.ink2_oa_lookup, profiles.<profile>.settings.env.ink2_oa_lookup`
- **Command line** `--set 'env.ink2_oa_lookup=JSON'`
- **Environment** `SP100_ENV__INK2_OA_LOOKUP`
- **Valid values** Integer accepted by Megla. Existing adapter default is 15. A request can supply lookup.
- **Legacy names and notes** INK2_OA_LOOKUP
- **Related settings** `engine_options.lookup`

### `env.strata_ink_prefill_cap`

Set Strata Inkling's prompt-row budget while another slot is decoding.

- **JSON paths** `settings.env.strata_ink_prefill_cap, profiles.<profile>.settings.env.strata_ink_prefill_cap`
- **Command line** `--set 'env.strata_ink_prefill_cap=JSON'`
- **Environment** `SP100_ENV__STRATA_INK_PREFILL_CAP`
- **Valid values** Nonnegative integer read at worker startup. Zero leaves the concurrent budget uncapped. Each prefilling slot can make at least one row of progress when the budget has room for prompt work.
- **Legacy names and notes** STRATA_INK_PREFILL_CAP
- **Related settings** `engine_options.parallel`

### `env.strata_split_cpu_share`

Control CPU expert work during prefill in the Strata layer-split worker.

- **JSON paths** `settings.env.strata_split_cpu_share, profiles.<profile>.settings.env.strata_split_cpu_share`
- **Command line** `--set 'env.strata_split_cpu_share=JSON'`
- **Environment** `SP100_ENV__STRATA_SPLIT_CPU_SHARE`
- **Valid values** Text 0 disables the CPU share. Use 1 to enable it on a supported layout. With the setting omitted, the worker enables it on a two-card layer split. The worker reads it at startup. Changing the execution path can change numerical results.
- **Legacy names and notes** STRATA_SPLIT_CPU_SHARE

### `env.fnx_pf_stage_used`

Stage only the selected experts for short prefill passes on the Flash-Next tensor-split worker.

- **JSON paths** `settings.env.fnx_pf_stage_used, profiles.<profile>.settings.env.fnx_pf_stage_used`
- **Command line** `--set 'env.fnx_pf_stage_used=JSON'`
- **Environment** `SP100_ENV__FNX_PF_STAGE_USED`
- **Valid values** Integer from 0 to 2147483647. Zero disables selected-expert staging. A positive value is the exclusive row limit for a one-chunk prefill pass using the supported expert cache. Latent experts and SSD-backed staging disable this path.
- **Legacy names and notes** FNX_PF_STAGE_USED

### `env.ink2_read_experts`

Limit expert picks by loop pass during two-card Megla prefill.

- **JSON paths** `settings.env.ink2_read_experts, profiles.<profile>.settings.env.ink2_read_experts`
- **Command line** `--set 'env.ink2_read_experts=JSON'`
- **Environment** `SP100_ENV__INK2_READ_EXPERTS`
- **Valid values** One to three comma-separated counts from 1 through 8. Omitted counts use all eight experts. Lower counts change model results. Decode always uses all expert picks.
- **Legacy names and notes** INK2_READ_EXPERTS
- **Related settings** `env.ink2_read_exact, num_passes`

### `env.ink2_read_exact`

Use the full expert count for newly computed rows near the end of the Megla prompt.

- **JSON paths** `settings.env.ink2_read_exact, profiles.<profile>.settings.env.ink2_read_exact`
- **Command line** `--set 'env.ink2_read_exact=JSON'`
- **Environment** `SP100_ENV__INK2_READ_EXACT`
- **Valid values** Nonnegative integer through 2147483647. Default 2048. Zero permits the configured expert limits throughout prefill. Cached rows retain their previous expert choices.
- **Legacy names and notes** INK2_READ_EXACT
- **Related settings** `env.ink2_read_experts`

### `env.ink2_watch`

Capture recent Megla request and generation text for the local GET /watch endpoint.

- **JSON paths** `settings.env.ink2_watch, profiles.<profile>.settings.env.ink2_watch`
- **Command line** `--set 'env.ink2_watch=JSON'`
- **Environment** `SP100_ENV__INK2_WATCH`
- **Valid values** Text 1 enables capture and text 0 disables it. Default 0. Keep this endpoint private and block it at any reverse proxy. The endpoint accepts direct loopback requests and replies with Cache-Control: no-store.
- **Legacy names and notes** INK2_WATCH

### `env.ink2_oa_mtp`

Set Megla HTTP's default number of draft proposals.

- **JSON paths** `settings.env.ink2_oa_mtp, profiles.<profile>.settings.env.ink2_oa_mtp`
- **Command line** `--set 'env.ink2_oa_mtp=JSON'`
- **Environment** `SP100_ENV__INK2_OA_MTP`
- **Valid values** Nonnegative integer. Default 3 with DSpark and 7 with the conventional DFlash 2 GGUF. Zero disables model drafts for requests without an mtp override.
- **Legacy names and notes** INK2_OA_MTP
- **Related settings** `inkling_drafter, env.ink2_d2_qmin`

### `env.ink2_d2_rows`

Set the minimum number of rows evaluated by the DFlash 2 drafter.

- **JSON paths** `settings.env.ink2_d2_rows, profiles.<profile>.settings.env.ink2_d2_rows`
- **Command line** `--set 'env.ink2_d2_rows=JSON'`
- **Environment** `SP100_ENV__INK2_D2_ROWS`
- **Valid values** Integer. The worker clamps it to 2 through 8 and defaults to 8.
- **Legacy names and notes** INK2_D2_ROWS
- **Related settings** `inkling_drafter, env.ink2_oa_mtp`

### `env.ink2_d2_qmin`

Stop proposing DFlash 2 tokens when the best candidate falls below this confidence.

- **JSON paths** `settings.env.ink2_d2_qmin, profiles.<profile>.settings.env.ink2_d2_qmin`
- **Command line** `--set 'env.ink2_d2_qmin=JSON'`
- **Environment** `SP100_ENV__INK2_D2_QMIN`
- **Valid values** Probability from 0 to 1. Default 0.7 in the launcher with the conventional DFlash 2 file, or 0.5 for the native worker.
- **Legacy names and notes** INK2_D2_QMIN
- **Related settings** `inkling_drafter, env.ink2_oa_mtp`

### `env.ink2_sampling`

Allow per-request sampling with Megla's native sampler.

- **JSON paths** `settings.env.ink2_sampling, profiles.<profile>.settings.env.ink2_sampling`
- **Command line** `--set 'env.ink2_sampling=JSON'`
- **Environment** `SP100_ENV__INK2_SAMPLING`
- **Valid values** 0 (default, greedy) or 1. With 1 the adapter reads request temperature, min_p and seed.
- **Legacy names and notes** INK2_SAMPLING
- **Related settings** `sampler, env.ink2_min_p`

### `env.ink2_min_p`

Set native Megla's fallback min-p when a request enables sampling.

- **JSON paths** `settings.env.ink2_min_p, profiles.<profile>.settings.env.ink2_min_p`
- **Command line** `--set 'env.ink2_min_p=JSON'`
- **Environment** `SP100_ENV__INK2_MIN_P`
- **Valid values** Probability from 0 to 1. Default 0.05.
- **Legacy names and notes** INK2_MIN_P
- **Related settings** `env.ink2_sampling`

### `env.ink2_think_budget`

Set Megla's reasoning token budgets by reasoning effort.

- **JSON paths** `settings.env.ink2_think_budget, profiles.<profile>.settings.env.ink2_think_budget`
- **Command line** `--set 'env.ink2_think_budget=JSON'`
- **Environment** `SP100_ENV__INK2_THINK_BUDGET`
- **Valid values** Comma-separated token counts in ascending effort order. Default 1024,4096,8192,16384,32768. The single value 0 disables the budget.
- **Legacy names and notes** INK2_THINK_BUDGET
- **Related settings** `env.ink2_think_budget_tools`

### `env.ink2_think_budget_tools`

Cap Megla's reasoning token budget on requests with tools.

- **JSON paths** `settings.env.ink2_think_budget_tools, profiles.<profile>.settings.env.ink2_think_budget_tools`
- **Command line** `--set 'env.ink2_think_budget_tools=JSON'`
- **Environment** `SP100_ENV__INK2_THINK_BUDGET_TOOLS`
- **Valid values** Nonnegative integer. Default 8192. Zero removes the additional cap.
- **Legacy names and notes** INK2_THINK_BUDGET_TOOLS
- **Related settings** `env.ink2_think_budget`

### `env.ink2_loop_call`

Enable Megla recovery inside a looping tool call.

- **JSON paths** `settings.env.ink2_loop_call, profiles.<profile>.settings.env.ink2_loop_call`
- **Command line** `--set 'env.ink2_loop_call=JSON'`
- **Environment** `SP100_ENV__INK2_LOOP_CALL`
- **Valid values** 1 (default) retries generation with a system note. 0 drops the looping call.
- **Legacy names and notes** INK2_LOOP_CALL
- **Related settings** `env.ink2_loop_call_note, tool_streaming`

### `env.ink2_loop_call_note`

Set Megla's system note when generation loops inside a tool call.

- **JSON paths** `settings.env.ink2_loop_call_note, profiles.<profile>.settings.env.ink2_loop_call_note`
- **Command line** `--set 'env.ink2_loop_call_note=JSON'`
- **Environment** `SP100_ENV__INK2_LOOP_CALL_NOTE`
- **Valid values** Text. Empty or unset uses the upstream note.
- **Legacy names and notes** INK2_LOOP_CALL_NOTE
- **Related settings** `env.ink2_loop_call`

### `env.ink2_loop_resample`

Select sampling for a Megla request recovering from a tool loop.

- **JSON paths** `settings.env.ink2_loop_resample, profiles.<profile>.settings.env.ink2_loop_resample`
- **Command line** `--set 'env.ink2_loop_resample=JSON'`
- **Environment** `SP100_ENV__INK2_LOOP_RESAMPLE`
- **Valid values** 0 retains the request's sampler settings, 1 (default) uses temperature 1, the configured loop min-p, and a fixed seed with the configured note, and 2 can sample before adding the note. The shared sampler uses its supported top-k limit.
- **Legacy names and notes** INK2_LOOP_RESAMPLE
- **Related settings** `env.ink2_loop_call`

### `env.ink2_loop_seed`

Set the fixed Megla tool-loop recovery seed.

- **JSON paths** `settings.env.ink2_loop_seed, profiles.<profile>.settings.env.ink2_loop_seed`
- **Command line** `--set 'env.ink2_loop_seed=JSON'`
- **Environment** `SP100_ENV__INK2_LOOP_SEED`
- **Valid values** Nonnegative integer up to 9223372036854775807. Default 20261130. Used when loop resampling is enabled.
- **Legacy names and notes** INK2_LOOP_SEED
- **Related settings** `env.ink2_loop_call`

### `env.ink2_loop_minp`

Set min-p for Megla tool-loop recovery sampling.

- **JSON paths** `settings.env.ink2_loop_minp, profiles.<profile>.settings.env.ink2_loop_minp`
- **Command line** `--set 'env.ink2_loop_minp=JSON'`
- **Environment** `SP100_ENV__INK2_LOOP_MINP`
- **Valid values** Integer from 0 to 999 in thousandths. Default 50, equivalent to min-p 0.05. Zero disables the cutoff. Used when loop resampling is enabled.
- **Legacy names and notes** INK2_LOOP_MINP
- **Related settings** `env.ink2_loop_resample`

### `env.ink2_loop_collapse`

Collapse repeated tool-loop steps in the Megla prompt.

- **JSON paths** `settings.env.ink2_loop_collapse, profiles.<profile>.settings.env.ink2_loop_collapse`
- **Command line** `--set 'env.ink2_loop_collapse=JSON'`
- **Environment** `SP100_ENV__INK2_LOOP_COLLAPSE`
- **Valid values** 1 (default) keeps the first step and summarizes repetitions. 0 disables collapse.
- **Legacy names and notes** INK2_LOOP_COLLAPSE
- **Related settings** `env.ink2_loop_call`

### `env.ink2_loop_sig`

Detect repeated Megla calls after masking variable values.

- **JSON paths** `settings.env.ink2_loop_sig, profiles.<profile>.settings.env.ink2_loop_sig`
- **Command line** `--set 'env.ink2_loop_sig=JSON'`
- **Environment** `SP100_ENV__INK2_LOOP_SIG`
- **Valid values** Nonnegative integer signature repetition threshold. Default 4. Zero disables signature matching.
- **Legacy names and notes** INK2_LOOP_SIG
- **Related settings** `env.ink2_loop_call`

### `env.ink2_loop_cycle_max`

Limit the tool-call cycle length checked by Megla.

- **JSON paths** `settings.env.ink2_loop_cycle_max, profiles.<profile>.settings.env.ink2_loop_cycle_max`
- **Command line** `--set 'env.ink2_loop_cycle_max=JSON'`
- **Environment** `SP100_ENV__INK2_LOOP_CYCLE_MAX`
- **Valid values** Integer. Default 5. When cycle detection is enabled, it checks lengths from two through the configured maximum, with a floor of three on that maximum. Prompt collapse checks lengths from one through the configured maximum, with a floor of one.
- **Legacy names and notes** INK2_LOOP_CYCLE_MAX
- **Related settings** `env.ink2_loop_call`

### `env.ink2_think_once`

Apply one Megla reasoning budget across a response.

- **JSON paths** `settings.env.ink2_think_once, profiles.<profile>.settings.env.ink2_think_once`
- **Command line** `--set 'env.ink2_think_once=JSON'`
- **Environment** `SP100_ENV__INK2_THINK_ONCE`
- **Valid values** 1 (default) retains the reasoning tally and prevents reopening reasoning where the engine supports token bans. 0 resets the tally between blocks.
- **Legacy names and notes** INK2_THINK_ONCE
- **Related settings** `env.ink2_loop_call`

### `env.ink2_loop_ban`

Rewind a looping Megla call and ban its starting token.

- **JSON paths** `settings.env.ink2_loop_ban, profiles.<profile>.settings.env.ink2_loop_ban`
- **Command line** `--set 'env.ink2_loop_ban=JSON'`
- **Environment** `SP100_ENV__INK2_LOOP_BAN`
- **Valid values** 1 (default) enables rewinding and token bans on compatible engines. 0 drops the repeated call without attempting a ban.
- **Legacy names and notes** INK2_LOOP_BAN
- **Related settings** `env.ink2_loop_call`

### `env.ink2_loop_user`

Add a user-role reminder when a Megla tool loop persists.

- **JSON paths** `settings.env.ink2_loop_user, profiles.<profile>.settings.env.ink2_loop_user`
- **Command line** `--set 'env.ink2_loop_user=JSON'`
- **Environment** `SP100_ENV__INK2_LOOP_USER`
- **Valid values** 1 (default) enables the reminder when system-note recovery is enabled. 0 disables it.
- **Legacy names and notes** INK2_LOOP_USER
- **Related settings** `env.ink2_loop_call`

### `env.ink2_loop_user_msg`

Customize the Megla user-role tool-loop reminder.

- **JSON paths** `settings.env.ink2_loop_user_msg, profiles.<profile>.settings.env.ink2_loop_user_msg`
- **Command line** `--set 'env.ink2_loop_user_msg=JSON'`
- **Environment** `SP100_ENV__INK2_LOOP_USER_MSG`
- **Valid values** Text. Supports the placeholders {what} and {n}. Empty or unset uses the upstream reminder.
- **Legacy names and notes** INK2_LOOP_USER_MSG
- **Related settings** `env.ink2_loop_call`

### `env.ink2_loop_last`

Run a Megla response without tools when a loop persists.

- **JSON paths** `settings.env.ink2_loop_last, profiles.<profile>.settings.env.ink2_loop_last`
- **Command line** `--set 'env.ink2_loop_last=JSON'`
- **Environment** `SP100_ENV__INK2_LOOP_LAST`
- **Valid values** Nonnegative integer repetition threshold for repeated calls. Default 0, which disables this fallback. Multi-step cycles use a three-round threshold when enabled.
- **Legacy names and notes** INK2_LOOP_LAST
- **Related settings** `env.ink2_loop_call`

### `env.ink2_tool_error`

Use the tool-error message marker in Megla prompts.

- **JSON paths** `settings.env.ink2_tool_error, profiles.<profile>.settings.env.ink2_tool_error`
- **Command line** `--set 'env.ink2_tool_error=JSON'`
- **Environment** `SP100_ENV__INK2_TOOL_ERROR`
- **Valid values** 0 (default) leaves the marker disabled. 1 enables it.
- **Legacy names and notes** INK2_TOOL_ERROR
- **Related settings** `env.ink2_loop_call`

### `env.ink2_lenient`

Recognize alternate tool-call forms in the Megla adapter.

- **JSON paths** `settings.env.ink2_lenient, profiles.<profile>.settings.env.ink2_lenient`
- **Command line** `--set 'env.ink2_lenient=JSON'`
- **Environment** `SP100_ENV__INK2_LENIENT`
- **Valid values** 1 (default) enables lenient parsing, including supported XML forms. 0 disables these additional forms.
- **Legacy names and notes** INK2_LENIENT
- **Related settings** `env.ink2_loop_call`

### `env.ink2_empty_step`

Retry an empty Megla tool-enabled response once.

- **JSON paths** `settings.env.ink2_empty_step, profiles.<profile>.settings.env.ink2_empty_step`
- **Command line** `--set 'env.ink2_empty_step=JSON'`
- **Environment** `SP100_ENV__INK2_EMPTY_STEP`
- **Valid values** 1 (default) retries after a system note. 0 disables this recovery.
- **Legacy names and notes** INK2_EMPTY_STEP
- **Related settings** `env.ink2_empty_note`

### `env.ink2_empty_note`

Set the system note for Megla's empty-response retry.

- **JSON paths** `settings.env.ink2_empty_note, profiles.<profile>.settings.env.ink2_empty_note`
- **Command line** `--set 'env.ink2_empty_note=JSON'`
- **Environment** `SP100_ENV__INK2_EMPTY_NOTE`
- **Valid values** Text. Empty or unset uses the upstream note.
- **Legacy names and notes** INK2_EMPTY_NOTE
- **Related settings** `env.ink2_empty_step`

### `env.ink2_att_pv`

Use the faster shared-memory attention value path for Megla's int8 cache.

- **JSON paths** `settings.env.ink2_att_pv, profiles.<profile>.settings.env.ink2_att_pv`
- **Command line** `--set 'env.ink2_att_pv=JSON'`
- **Environment** `SP100_ENV__INK2_ATT_PV`
- **Valid values** 1 (default) enables the path. 0 restores the earlier path.
- **Legacy names and notes** INK2_ATT_PV
- **Related settings** `backend, context`

### `env.fnx_ssd_experts`

Use SSD-backed Flash-Next expert loading.

- **JSON paths** `settings.env.fnx_ssd_experts, profiles.<profile>.settings.env.fnx_ssd_experts`
- **Command line** `--set 'env.fnx_ssd_experts=JSON'`
- **Environment** `SP100_ENV__FNX_SSD_EXPERTS`
- **Valid values** 0 (default) or 1. Enabling requires a --unified --32g build, a supported UD-Q4_K_XL run configuration, SSD storage and its matching routing, staging and DMA settings.
- **Legacy names and notes** FNX_SSD_EXPERTS
- **Related settings** `strata_config, env.fnx_ssd_ram_gib, env.fnx_ssd_ahead, env.fnx_ssd_threads, env.fnx_ssd_copiers`

### `env.fnx_ssd_ram_gib`

Cap the SSD-backed Flash-Next expert cache in GiB per GPU.

- **JSON paths** `settings.env.fnx_ssd_ram_gib, profiles.<profile>.settings.env.fnx_ssd_ram_gib`
- **Command line** `--set 'env.fnx_ssd_ram_gib=JSON'`
- **Environment** `SP100_ENV__FNX_SSD_RAM_GIB`
- **Valid values** Nonnegative number. The native default is 0. The generated upstream profiles use 9.5 with 32 GB and 25 for exact UD-Q4_K_XL with 64 GB.
- **Legacy names and notes** FNX_SSD_RAM_GIB
- **Related settings** `env.fnx_ssd_experts`

### `env.fnx_ssd_ahead`

Read Flash-Next experts ahead while processing a prompt.

- **JSON paths** `settings.env.fnx_ssd_ahead, profiles.<profile>.settings.env.fnx_ssd_ahead`
- **Command line** `--set 'env.fnx_ssd_ahead=JSON'`
- **Environment** `SP100_ENV__FNX_SSD_AHEAD`
- **Valid values** 1 through 6 layers. Native default 2. The exact UD-Q4_K_XL 64 GB profile sets 1.
- **Legacy names and notes** FNX_SSD_AHEAD
- **Related settings** `env.fnx_ssd_experts, env.fnx_ssd_threads`

### `env.fnx_ssd_threads`

Set the number of SSD readers for prompt staging and expert-cache initialization.

- **JSON paths** `settings.env.fnx_ssd_threads, profiles.<profile>.settings.env.fnx_ssd_threads`
- **Command line** `--set 'env.fnx_ssd_threads=JSON'`
- **Environment** `SP100_ENV__FNX_SSD_THREADS`
- **Valid values** Positive integer. Native default 8.
- **Legacy names and notes** FNX_SSD_THREADS
- **Related settings** `env.fnx_ssd_experts, env.fnx_ssd_ahead`

### `env.fnx_ssd_copiers`

Set the number of parallel SSD readers alongside each Flash-Next decode copier.

- **JSON paths** `settings.env.fnx_ssd_copiers, profiles.<profile>.settings.env.fnx_ssd_copiers`
- **Command line** `--set 'env.fnx_ssd_copiers=JSON'`
- **Environment** `SP100_ENV__FNX_SSD_COPIERS`
- **Valid values** Nonnegative integer. Default 4. At 0 the copier reads the file itself.
- **Legacy names and notes** FNX_SSD_COPIERS
- **Related settings** `env.fnx_ssd_experts`

### `env.fnx_pf_refill`

Set the Flash-Next split worker's default expert-cache refill mode after prompt prefill.

- **JSON paths** `settings.env.fnx_pf_refill, profiles.<profile>.settings.env.fnx_pf_refill`
- **Command line** `--set 'env.fnx_pf_refill=JSON'`
- **Environment** `SP100_ENV__FNX_PF_REFILL`
- **Valid values** 0 (default) disables refill. 1 refills eligible slots through the copier when available. 2 refills them before the first decode window. Mode 1 falls back to 2 when the copier is unavailable.
- **Legacy names and notes** FNX_PF_REFILL
- **Related settings** `env.fnx_pf_refill_file`

### `env.fnx_pf_refill_file`

Read the Flash-Next split worker's refill mode when it returns eligible slots borrowed for prefill.

- **JSON paths** `settings.env.fnx_pf_refill_file, profiles.<profile>.settings.env.fnx_pf_refill_file`
- **Command line** `--set 'env.fnx_pf_refill_file=JSON'`
- **Environment** `SP100_ENV__FNX_PF_REFILL_FILE`
- **Valid values** Path to a text file containing 0, 1, or 2 as defined by env.fnx_pf_refill. The worker falls back to the startup mode when the file cannot be read or parsed. Requires support for refilling borrowed slots in the chosen cache layout.
- **Legacy names and notes** FNX_PF_REFILL_FILE
- **Related settings** `env.fnx_pf_refill`

### `env.fnx_prefetch`

Enable next-layer expert prefetch in the Flash-Next split worker.

- **JSON paths** `settings.env.fnx_prefetch, profiles.<profile>.settings.env.fnx_prefetch`
- **Command line** `--set 'env.fnx_prefetch=JSON'`
- **Environment** `SP100_ENV__FNX_PREFETCH`
- **Valid values** 0 (default) or 1. Enabling requires the DMA copy path and an inactive prefetch probe.
- **Legacy names and notes** FNX_PREFETCH
- **Related settings** `env.fnx_prefetch_want, env.fnx_prefetch_file, env.fnx_noc_file`

### `env.fnx_prefetch_want`

Set the initial number of expert prefetch guesses per row.

- **JSON paths** `settings.env.fnx_prefetch_want, profiles.<profile>.settings.env.fnx_prefetch_want`
- **Command line** `--set 'env.fnx_prefetch_want=JSON'`
- **Environment** `SP100_ENV__FNX_PREFETCH_WANT`
- **Valid values** Integer 0 through 10. The default is 10. Zero disables the guesses while keeping the configured prefetch path available.
- **Legacy names and notes** FNX_PREFETCH_WANT
- **Related settings** `env.fnx_prefetch, env.fnx_prefetch_file`

### `env.fnx_prefetch_file`

Update the Flash-Next split worker's expert prefetch count while it runs.

- **JSON paths** `settings.env.fnx_prefetch_file, profiles.<profile>.settings.env.fnx_prefetch_file`
- **Command line** `--set 'env.fnx_prefetch_file=JSON'`
- **Environment** `SP100_ENV__FNX_PREFETCH_FILE`
- **Valid values** Path to a text file containing one integer from 0 through 10. Requires env.fnx_prefetch at startup. The worker retains the current count if the file cannot be read or parsed.
- **Legacy names and notes** FNX_PREFETCH_FILE
- **Related settings** `env.fnx_prefetch, env.fnx_prefetch_want`

### `env.fnx_route_prior`

Set the initial preference for already cached experts past each token's top two choices.

- **JSON paths** `settings.env.fnx_route_prior, profiles.<profile>.settings.env.fnx_route_prior`
- **Command line** `--set 'env.fnx_route_prior=JSON'`
- **Environment** `SP100_ENV__FNX_ROUTE_PRIOR`
- **Valid values** Nonnegative number. The default is 0. Positive values can change model output.
- **Legacy names and notes** FNX_ROUTE_PRIOR
- **Related settings** `env.fnx_route_prior_file`

### `env.fnx_route_prior_file`

Update the Flash-Next split worker's routing preference while it runs.

- **JSON paths** `settings.env.fnx_route_prior_file, profiles.<profile>.settings.env.fnx_route_prior_file`
- **Command line** `--set 'env.fnx_route_prior_file=JSON'`
- **Environment** `SP100_ENV__FNX_ROUTE_PRIOR_FILE`
- **Valid values** Path to a text file containing one number from 0 through 4. Live values are clamped to this range. A valid update of 0 disables the preference.
- **Legacy names and notes** FNX_ROUTE_PRIOR_FILE
- **Related settings** `env.fnx_route_prior`

### `env.ink2_engine_seconds`

Limit the time a Megla HTTP request can use its inference slot.

- **JSON paths** `settings.env.ink2_engine_seconds, profiles.<profile>.settings.env.ink2_engine_seconds`
- **Command line** `--set 'env.ink2_engine_seconds=JSON'`
- **Environment** `SP100_ENV__INK2_ENGINE_SECONDS`
- **Valid values** Finite positive seconds. Defaults to 7200. Applies to streaming, buffered responses, and schema retries as one execution budget. Queue time has a separate limit.
- **Legacy names and notes** INK2_ENGINE_SECONDS

### `env.fnx_batch_stats`

Log timing breakdowns for Flash-Next split-worker batched decode.

- **JSON paths** `settings.env.fnx_batch_stats, profiles.<profile>.settings.env.fnx_batch_stats`
- **Command line** `--set 'env.fnx_batch_stats=JSON'`
- **Environment** `SP100_ENV__FNX_BATCH_STATS`
- **Valid values** Use integer text 1 to enable or 0 to disable (default). Read once by the native batch decoder. Writes means for each block of 100 batch decode windows, including verification, drafting, and time between windows. Serial requests do not contribute.
- **Legacy names and notes** FNX_BATCH_STATS
- **Related settings** `engine_options.batch`

### `env.fnx_clock_k`

Set the Flash-Next GCLOCK expert-cache reference count limit.

- **JSON paths** `settings.env.fnx_clock_k, profiles.<profile>.settings.env.fnx_clock_k`
- **Command line** `--set 'env.fnx_clock_k=JSON'`
- **Environment** `SP100_ENV__FNX_CLOCK_K`
- **Valid values** Integer text from 1 to 63. Defaults to 1. Upstream UD-Q4_K_XL profiles use 3.
- **Legacy names and notes** FNX_CLOCK_K
- **Related settings** `env.fnx_expert_dyn_gib`

### `env.fnx_qsa_tile`

Score several Flash-Next QSA query rows together in prompt and verification windows.

- **JSON paths** `settings.env.fnx_qsa_tile, profiles.<profile>.settings.env.fnx_qsa_tile`
- **Command line** `--set 'env.fnx_qsa_tile=JSON'`
- **Environment** `SP100_ENV__FNX_QSA_TILE`
- **Valid values** Use 0 for the untiled scorer or 1 to enable tiled scoring. Defaults to 0 if unset. This setting is read at worker startup.
- **Legacy names and notes** FNX_QSA_TILE
- **Related settings** `env.fnx_qsa_stage`

### `env.fnx_qsa_stage`

Stage Flash-Next QSA index keys in shared memory for small attention windows.

- **JSON paths** `settings.env.fnx_qsa_stage, profiles.<profile>.settings.env.fnx_qsa_stage`
- **Command line** `--set 'env.fnx_qsa_stage=JSON'`
- **Environment** `SP100_ENV__FNX_QSA_STAGE`
- **Valid values** Use 0 for the original scorer or 1 for the staged scorer. Defaults to 0. Requires env.fnx_qsa_tile=1 and a window of at most four rows.
- **Legacy names and notes** FNX_QSA_STAGE
- **Related settings** `env.fnx_qsa_tile`

### `env.fnx_expert_dyn_gib`

Set the Flash-Next VRAM expert-cache space eligible for dynamic replacement.

- **JSON paths** `settings.env.fnx_expert_dyn_gib, profiles.<profile>.settings.env.fnx_expert_dyn_gib`
- **Command line** `--set 'env.fnx_expert_dyn_gib=JSON'`
- **Environment** `SP100_ENV__FNX_EXPERT_DYN_GIB`
- **Valid values** Decimal GiB in text. Requires the RAM expert cache. Size this with FNX_EXPERT_RAM_GIB and available VRAM.
- **Legacy names and notes** FNX_EXPERT_DYN_GIB
- **Related settings** `env.fnx_clock_k`

### `env.fnx_numa_ring`

Choose NUMA placement for the Flash-Next pinned exchange buffers.

- **JSON paths** `settings.env.fnx_numa_ring, profiles.<profile>.settings.env.fnx_numa_ring`
- **Command line** `--set 'env.fnx_numa_ring=JSON'`
- **Environment** `SP100_ENV__FNX_NUMA_RING`
- **Valid values** 0 leaves normal allocation in place. 1 selects the card-local node and 2 selects the next card’s node. Defaults to 0. Explicit thread memory policies and CPU-affinity constraints take precedence.
- **Legacy names and notes** FNX_NUMA_RING

### `env.fnx_draft_adapt`

Select the Flash-Next serial MTP draft length using acceptance history.

- **JSON paths** `settings.env.fnx_draft_adapt, profiles.<profile>.settings.env.fnx_draft_adapt`
- **Command line** `--set 'env.fnx_draft_adapt=JSON'`
- **Environment** `SP100_ENV__FNX_DRAFT_ADAPT`
- **Valid values** Use 1 for adaptive length (default) or 0 to use the configured maximum. Applies when serial MTP drafting is enabled. A matching fitted draft-stop rule takes precedence.
- **Legacy names and notes** FNX_DRAFT_ADAPT
- **Related settings** `env.fnx_draft_cost_live, env.fnx_draft_stop_iso`

### `env.fnx_draft_cost_live`

Use observed decode round costs to adapt Flash-Next serial draft length.

- **JSON paths** `settings.env.fnx_draft_cost_live, profiles.<profile>.settings.env.fnx_draft_cost_live`
- **Command line** `--set 'env.fnx_draft_cost_live=JSON'`
- **Environment** `SP100_ENV__FNX_DRAFT_COST_LIVE`
- **Valid values** Use 1 to use measured costs when enough samples are available (default) or 0 to use only the configured cost estimates. Acceptance feedback remains active when env.fnx_draft_adapt=1. This setting is read when generation starts from the worker environment.
- **Legacy names and notes** FNX_DRAFT_COST_LIVE
- **Related settings** `env.fnx_draft_adapt, env.fnx_round_ms, env.fnx_draft_row_ms, env.fnx_draft_call_ms`

### `env.fnx_round_ms`

Set the base Flash-Next serial speculative round cost estimate.

- **JSON paths** `settings.env.fnx_round_ms, profiles.<profile>.settings.env.fnx_round_ms`
- **Command line** `--set 'env.fnx_round_ms=JSON'`
- **Environment** `SP100_ENV__FNX_ROUND_MS`
- **Valid values** Positive milliseconds as decimal text. The native fallback is 11.2. Used before live measurements are available or when env.fnx_draft_cost_live=0.
- **Legacy names and notes** FNX_ROUND_MS
- **Related settings** `env.fnx_draft_cost_live`

### `env.fnx_draft_row_ms`

Set the added verification cost estimate per Flash-Next draft token.

- **JSON paths** `settings.env.fnx_draft_row_ms, profiles.<profile>.settings.env.fnx_draft_row_ms`
- **Command line** `--set 'env.fnx_draft_row_ms=JSON'`
- **Environment** `SP100_ENV__FNX_DRAFT_ROW_MS`
- **Valid values** Nonnegative milliseconds as decimal text. The native fallback is 1.3. Used to estimate the added cost of a longer draft.
- **Legacy names and notes** FNX_DRAFT_ROW_MS
- **Related settings** `env.fnx_round_ms, env.fnx_draft_call_ms`

### `env.fnx_draft_call_ms`

Set the cost estimate of a Flash-Next MTP call after the first draft token.

- **JSON paths** `settings.env.fnx_draft_call_ms, profiles.<profile>.settings.env.fnx_draft_call_ms`
- **Command line** `--set 'env.fnx_draft_call_ms=JSON'`
- **Environment** `SP100_ENV__FNX_DRAFT_CALL_MS`
- **Valid values** Nonnegative milliseconds as decimal text. The native fallback is 0.65. Used to estimate the added cost of a longer draft.
- **Legacy names and notes** FNX_DRAFT_CALL_MS
- **Related settings** `env.fnx_round_ms, env.fnx_draft_row_ms`

### `env.fnx_draft_stop_iso`

Load a fitted Flash-Next MTP draft-stop rule.

- **JSON paths** `settings.env.fnx_draft_stop_iso, profiles.<profile>.settings.env.fnx_draft_stop_iso`
- **Command line** `--set 'env.fnx_draft_stop_iso=JSON'`
- **Environment** `SP100_ENV__FNX_DRAFT_STOP_ISO`
- **Valid values** Path to a fitted rule table. Unset disables the rule. The upstream UD-Q4_K_XL 96 GB run profiles supply the matching table with the default draft vocabulary. A matching entry overrides the adaptive length planner and minimum draft probability in serial generation. Batched generation does not use this rule.
- **Legacy names and notes** FNX_DRAFT_STOP_ISO
- **Related settings** `env.fnx_draft_stop_iso_theta, env.fnx_draft_trace`

### `env.fnx_draft_stop_iso_theta`

Override the threshold in all loaded Flash-Next MTP draft-stop rules.

- **JSON paths** `settings.env.fnx_draft_stop_iso_theta, profiles.<profile>.settings.env.fnx_draft_stop_iso_theta`
- **Command line** `--set 'env.fnx_draft_stop_iso_theta=JSON'`
- **Environment** `SP100_ENV__FNX_DRAFT_STOP_ISO_THETA`
- **Valid values** Decimal probability text. Takes effect only with a valid loaded rule table.
- **Legacy names and notes** FNX_DRAFT_STOP_ISO_THETA
- **Related settings** `env.fnx_draft_stop_iso`

### `env.fnx_draft_trace`

Append Flash-Next MTP round telemetry for fitting a draft-stop rule.

- **JSON paths** `settings.env.fnx_draft_trace, profiles.<profile>.settings.env.fnx_draft_trace`
- **Command line** `--set 'env.fnx_draft_trace=JSON'`
- **Environment** `SP100_ENV__FNX_DRAFT_TRACE`
- **Valid values** Writable output file path. Unset disables tracing. Only serial generation writes this telemetry. Use a separate trace file for each benchmark arm.
- **Legacy names and notes** FNX_DRAFT_TRACE
- **Related settings** `env.fnx_draft_stop_iso`

### `env.fnx_noc_file`

Update lane selection, expert DMA splitting and routing memo settings while the Flash-Next split worker runs.

- **JSON paths** `settings.env.fnx_noc_file, profiles.<profile>.settings.env.fnx_noc_file`
- **Command line** `--set 'env.fnx_noc_file=JSON'`
- **Environment** `SP100_ENV__FNX_NOC_FILE`
- **Valid values** Path to a text file with three space-separated integers in order. Lane selection is 0 for default, 4 or 8 for lanes per row, or 9 to select by decode window. DMA split is 0, 1, or 2. Routing memo is 0 or 1 and uses the prefetch resources. Changes recapture the relevant CUDA graphs.
- **Legacy names and notes** FNX_NOC_FILE
- **Related settings** `env.fnx_prefetch`

### `env.fnx_dense_h`

Set the initial experimental half-precision dense kernel mode in the Flash-Next split worker.

- **JSON paths** `settings.env.fnx_dense_h, profiles.<profile>.settings.env.fnx_dense_h`
- **Command line** `--set 'env.fnx_dense_h=JSON'`
- **Environment** `SP100_ENV__FNX_DENSE_H`
- **Valid values** 0 (default) disables it. 1 or 2 select different kernel layouts. It requires eligible matrices, windows and an int8 activation twin. It can change numerical results.
- **Legacy names and notes** FNX_DENSE_H
- **Related settings** `env.fnx_dense_h_file`

### `env.fnx_dense_h_file`

Update the Flash-Next split worker's experimental half-precision dense kernel mode while it runs.

- **JSON paths** `settings.env.fnx_dense_h_file, profiles.<profile>.settings.env.fnx_dense_h_file`
- **Command line** `--set 'env.fnx_dense_h_file=JSON'`
- **Environment** `SP100_ENV__FNX_DENSE_H_FILE`
- **Valid values** Path to a text file containing 0, 1, or 2 as defined by env.fnx_dense_h. A valid update takes effect on the next eligible dispatch after polling.
- **Legacy names and notes** FNX_DENSE_H_FILE
- **Related settings** `env.fnx_dense_h`

### `env.ink2_pictures`

Control automatic Megla projector setup when conventional files are available.

- **JSON paths** `settings.env.ink2_pictures, profiles.<profile>.settings.env.ink2_pictures`
- **Command line** `--set 'env.ink2_pictures=JSON'`
- **Environment** `SP100_ENV__INK2_PICTURES`
- **Valid values** Text 0 disables automatic setup. Normal default enables it.
- **Legacy names and notes** INK2_PICTURES
- **Related settings** `vision_device, data_dir`

## Strata run configuration

### `strata_settings.<field>`

Configure a field belonging to the Strata run format.

- **JSON paths** `settings.strata_settings.<field>, profiles.<profile>.settings.strata_settings.<field>`
- **Command line** `--set 'strata_settings.<field>=JSON'`
- **Environment** `SP100_STRATA_SETTINGS (whole JSON object)`
- **Valid values** Use the field as defined by the pinned Strata adapter. For nested fields on the command line, pass the JSON object for the first key. Environment inputs use the whole STRATA_SETTINGS object.
- **Related settings** `strata_settings, strata_config`

### `strata_settings.lazy_load`

Defer Strata worker loading in the run configuration.

- **JSON paths** `settings.strata_settings.lazy_load, profiles.<profile>.settings.strata_settings.lazy_load`
- **Command line** `--set 'strata_settings.lazy_load=JSON'`
- **Environment** `SP100_STRATA_SETTINGS (whole JSON object)`
- **Valid values** Boolean. true activates lazy loading. An explicit server lazy flag also enables it.
- **Related settings** `server_options.lazy`

### `strata_settings.tokenizer`

Locate the tokenizer files for Strata serving.

- **JSON paths** `settings.strata_settings.tokenizer, profiles.<profile>.settings.strata_settings.tokenizer`
- **Command line** `--set 'strata_settings.tokenizer=JSON'`
- **Environment** `SP100_STRATA_SETTINGS (whole JSON object)`
- **Valid values** Nonempty path to supported tokenizer assets. Required by configured Strata HTTP unless supplied by the imported run.
- **Related settings** `strata_config, model`

### `strata_settings.cwd`

Set the Strata worker working directory.

- **JSON paths** `settings.strata_settings.cwd, profiles.<profile>.settings.strata_settings.cwd`
- **Command line** `--set 'strata_settings.cwd=JSON'`
- **Environment** `SP100_STRATA_SETTINGS (whole JSON object)`
- **Valid values** Nonempty directory path. Defaults to the launch directory. Relative paths in saved worker arguments use this directory.
- **Related settings** `strata_config, model`

### `strata_settings.drafting`

Choose the Strata run's drafting policy.

- **JSON paths** `settings.strata_settings.drafting, profiles.<profile>.settings.strata_settings.drafting`
- **Command line** `--set 'strata_settings.drafting=JSON'`
- **Environment** `SP100_STRATA_SETTINGS (whole JSON object)`
- **Valid values** The layer adapter accepts auto, mtp, dflash2, or off where supported. The split planner honors off in the absence of an explicit spec flag.
- **Related settings** `engine_options.draft, engine_options.mtp, engine_options.spec`

### `strata_settings.user_args`

Supply Strata user worker arguments in its saved-run format.

- **JSON paths** `settings.strata_settings.user_args, profiles.<profile>.settings.strata_settings.user_args`
- **Command line** `--set 'strata_settings.user_args=JSON'`
- **Environment** `SP100_STRATA_SETTINGS (whole JSON object)`
- **Valid values** Array of strings. Uses native flag and operand spelling. Higher-priority arrays replace the entire list.
- **Related settings** `engine_options, strata_config`

### `strata_settings.vision`

Supply the Strata projector configuration.

- **JSON paths** `settings.strata_settings.vision, profiles.<profile>.settings.strata_settings.vision`
- **Command line** `--set 'strata_settings.vision=JSON'`
- **Environment** `SP100_STRATA_SETTINGS (whole JSON object)`
- **Valid values** JSON object. External Strata Inkling vision requires mmproj and model. CUDA placement additionally requires the staged adapter and a capable reader.
- **Related settings** `strata_settings.vision.mmproj, strata_settings.vision.model, strata_settings.vision.exe, vision_device`

### `strata_settings.vision.mmproj`

Set the GGUF projector path for Strata's external image reader.

- **JSON paths** `settings.strata_settings.vision.mmproj, profiles.<profile>.settings.strata_settings.vision.mmproj`
- **Command line** `--set 'strata_settings.vision=OBJECT'`
- **Environment** `SP100_STRATA_SETTINGS (whole JSON object)`
- **Valid values** Readable model file path.
- **Related settings** `strata_settings.vision, strata_settings.vision.model`

### `strata_settings.vision.model`

Set the text vocabulary GGUF path for the external Strata Inkling projector.

- **JSON paths** `settings.strata_settings.vision.model, profiles.<profile>.settings.strata_settings.vision.model`
- **Command line** `--set 'strata_settings.vision=OBJECT'`
- **Environment** `SP100_STRATA_SETTINGS (whole JSON object)`
- **Valid values** Readable compatible GGUF path.
- **Related settings** `strata_settings.vision.mmproj`

### `strata_settings.vision.exe`

Override the external vision helper executable.

- **JSON paths** `settings.strata_settings.vision.exe, profiles.<profile>.settings.strata_settings.vision.exe`
- **Command line** `--set 'strata_settings.vision=OBJECT'`
- **Environment** `SP100_STRATA_SETTINGS (whole JSON object)`
- **Valid values** Executable path for the chosen CPU or CUDA projector device.
- **Related settings** `strata_settings.vision, vision_device`

### `strata_settings.split_fallback`

Define the layer worker used if split startup fails.

- **JSON paths** `settings.strata_settings.split_fallback, profiles.<profile>.settings.strata_settings.split_fallback`
- **Command line** `--set 'strata_settings.split_fallback=JSON'`
- **Environment** `SP100_STRATA_SETTINGS (whole JSON object)`
- **Valid values** Strata run object specifying a fallback executable, arguments, and optional environment and working directory. Configured unified mode points its executable to the bundled layer worker.
- **Related settings** `strata_config, server_options.lazy`

### `strata_settings.backend`

Select the Strata adapter's compute platform.

- **JSON paths** `settings.strata_settings.backend, profiles.<profile>.settings.strata_settings.backend`
- **Command line** `--set 'strata_settings.backend=JSON'`
- **Environment** `SP100_STRATA_SETTINGS (whole JSON object)`
- **Valid values** Backend accepted by the pinned Strata adapter, such as cuda, cpu, hip, sycl, or metal where available. Launcher backend selects the worker implementation.
- **Related settings** `backend, vision_device`

### `strata_settings.gpu`

Select Strata's GPUs using the run-file interface.

- **JSON paths** `settings.strata_settings.gpu, profiles.<profile>.settings.strata_settings.gpu`
- **Command line** `--set 'strata_settings.gpu=JSON'`
- **Environment** `SP100_STRATA_SETTINGS (whole JSON object)`
- **Valid values** Strata GPU selection, typically one or more device numbers. Hardware roles and the chosen worker determine the effective visibility.
- **Related settings** `server_options.gpu, engine_options.gpus`

### `strata_settings.layer_split`

Set the Strata run's layer split policy.

- **JSON paths** `settings.strata_settings.layer_split, profiles.<profile>.settings.strata_settings.layer_split`
- **Command line** `--set 'strata_settings.layer_split=JSON'`
- **Environment** `SP100_STRATA_SETTINGS (whole JSON object)`
- **Valid values** auto or a layout accepted by the selected Strata worker and adapter. It belongs to the layer path.
- **Related settings** `engine_options.layer_split, strata_settings.gpu`

### `strata_settings.model_name`

Set the model identifier advertised by Strata.

- **JSON paths** `settings.strata_settings.model_name, profiles.<profile>.settings.strata_settings.model_name`
- **Command line** `--set 'strata_settings.model_name=JSON'`
- **Environment** `SP100_STRATA_SETTINGS (whole JSON object)`
- **Valid values** Model name string used by the adapter and its compatibility routes.
- **Related settings** `model, strata_settings.aliases`

### `strata_settings.aliases`

Add model identifiers that may be used in requests.

- **JSON paths** `settings.strata_settings.aliases, profiles.<profile>.settings.strata_settings.aliases`
- **Command line** `--set 'strata_settings.aliases=JSON'`
- **Environment** `SP100_STRATA_SETTINGS (whole JSON object)`
- **Valid values** Names in the format accepted by the Strata run file. The adapter checks them when strict model matching is enabled.
- **Related settings** `strata_settings.model_name, server_options.strict_model`

### `strata_settings.max_queue`

Set Strata's pending request capacity in the run file.

- **JSON paths** `settings.strata_settings.max_queue, profiles.<profile>.settings.strata_settings.max_queue`
- **Command line** `--set 'strata_settings.max_queue=JSON'`
- **Environment** `SP100_STRATA_SETTINGS (whole JSON object)`
- **Valid values** Integer 0–4096. Zero disallows queueing. The server option can override it.
- **Related settings** `server_options.max_queue, strata_settings.queue_timeout`

### `strata_settings.queue_timeout`

Set the Strata run's pending request deadline.

- **JSON paths** `settings.strata_settings.queue_timeout, profiles.<profile>.settings.strata_settings.queue_timeout`
- **Command line** `--set 'strata_settings.queue_timeout=JSON'`
- **Environment** `SP100_STRATA_SETTINGS (whole JSON object)`
- **Valid values** Finite seconds from 0.1 through 600. Requires max_queue. The server option can override it.
- **Related settings** `strata_settings.max_queue, server_options.queue_timeout`

### `strata_settings.reasoning_budget_tokens`

Set the Strata adapter's default reasoning token budget.

- **JSON paths** `settings.strata_settings.reasoning_budget_tokens, profiles.<profile>.settings.strata_settings.reasoning_budget_tokens`
- **Command line** `--set 'strata_settings.reasoning_budget_tokens=JSON'`
- **Environment** `SP100_STRATA_SETTINGS (whole JSON object)`
- **Valid values** Nonnegative integer. Zero or an omitted value leaves the configurable cap unset.
- **Related settings** `sampling, tool_streaming`

### `strata_settings.fit_max_tokens`

Choose whether to clamp the output budget to the remaining context.

- **JSON paths** `settings.strata_settings.fit_max_tokens, profiles.<profile>.settings.strata_settings.fit_max_tokens`
- **Command line** `--set 'strata_settings.fit_max_tokens=JSON'`
- **Environment** `SP100_STRATA_SETTINGS (whole JSON object)`
- **Valid values** Boolean. The pinned adapter defaults to clamping.
- **Related settings** `context, server_options.no_fit_max_tokens`

### `strata_settings.anthropic_thinking`

Control Strata thinking for Anthropic requests that omit an explicit choice.

- **JSON paths** `settings.strata_settings.anthropic_thinking, profiles.<profile>.settings.strata_settings.anthropic_thinking`
- **Command line** `--set 'strata_settings.anthropic_thinking=JSON'`
- **Environment** `SP100_STRATA_SETTINGS (whole JSON object)`
- **Valid values** model or on_request.
- **Related settings** `strata_settings.reasoning_budget_tokens`

### `strata_settings.effort_position`

Choose where the Strata adapter places reasoning effort in the prompt.

- **JSON paths** `settings.strata_settings.effort_position, profiles.<profile>.settings.strata_settings.effort_position`
- **Command line** `--set 'strata_settings.effort_position=JSON'`
- **Environment** `SP100_STRATA_SETTINGS (whole JSON object)`
- **Valid values** start (default) or end. The end position can retain more cached prompt when effort changes.
- **Related settings** `strata_settings.reasoning_budget_tokens`

### `strata_settings.idle_unload_s`

Set idle unloading in the Strata run file.

- **JSON paths** `settings.strata_settings.idle_unload_s, profiles.<profile>.settings.strata_settings.idle_unload_s`
- **Command line** `--set 'strata_settings.idle_unload_s=JSON'`
- **Environment** `SP100_STRATA_SETTINGS (whole JSON object)`
- **Valid values** Nonnegative duration in seconds. Zero or omission leaves idle unloading disabled.
- **Related settings** `strata_settings.lazy_load, server_options.idle_unload`

### `strata_settings.shared_defaults`

Set the initial shared request defaults for a configured Strata service.

- **JSON paths** `settings.strata_settings.shared_defaults, profiles.<profile>.settings.strata_settings.shared_defaults`
- **Command line** `--set 'strata_settings.shared_defaults=JSON'`
- **Environment** `SP100_STRATA_SETTINGS (whole JSON object)`
- **Valid values** An object of the fields accepted by POST /settings. A persisted API update takes effect when the instance starts, including an explicit empty object that clears previous defaults.
- **Related settings** `sampling, create_recipe`

### `strata_settings.vram_reserves`

Initialize the runtime Strata VRAM reserve policy.

- **JSON paths** `settings.strata_settings.vram_reserves, profiles.<profile>.settings.strata_settings.vram_reserves`
- **Command line** `--set 'strata_settings.vram_reserves=JSON'`
- **Environment** `SP100_STRATA_SETTINGS (whole JSON object)`
- **Valid values** An object with optional default in MiB and devices keyed by CUDA index. A null default keeps the worker's startup reserve. The policy applies when the worker loads and it supports live VRAM resizing.
- **Related settings** `create_recipe, strata_settings.lazy_load`

### `strata_settings.mtp`

Choose whether the Strata adapter enables its configured draft layer.

- **JSON paths** `settings.strata_settings.mtp, profiles.<profile>.settings.strata_settings.mtp`
- **Command line** `--set 'strata_settings.mtp=JSON'`
- **Environment** `SP100_STRATA_SETTINGS (whole JSON object)`
- **Valid values** Boolean. false requests startup without MTP. The split planner honors it when spec is not set explicitly.
- **Related settings** `strata_settings.drafting, engine_options.spec`

### `strata_settings.engine_silence_s`

Limit how long the Strata adapter waits for worker output.

- **JSON paths** `settings.strata_settings.engine_silence_s, profiles.<profile>.settings.strata_settings.engine_silence_s`
- **Command line** `--set 'strata_settings.engine_silence_s=JSON'`
- **Environment** `SP100_STRATA_SETTINGS (whole JSON object)`
- **Valid values** Nonnegative seconds. The adapter default is 300. Zero disables this worker silence deadline.
- **Related settings** `server_options.queue_timeout`

### `strata_settings.api_monitor`

Enable Strata request monitoring through the run file.

- **JSON paths** `settings.strata_settings.api_monitor, profiles.<profile>.settings.strata_settings.api_monitor`
- **Command line** `--set 'strata_settings.api_monitor=JSON'`
- **Environment** `SP100_STRATA_SETTINGS (whole JSON object)`
- **Valid values** Boolean. The adapter keeps recent request prompts and replies in memory when enabled.
- **Related settings** `server_options.api_monitor`

### `strata_settings.open_browser`

Open the Strata chat page when the model is ready.

- **JSON paths** `settings.strata_settings.open_browser, profiles.<profile>.settings.strata_settings.open_browser`
- **Command line** `--set 'strata_settings.open_browser=JSON'`
- **Environment** `SP100_STRATA_SETTINGS (whole JSON object)`
- **Valid values** Boolean. Strata opens the browser when --open is supplied and this value is absent or true. False vetoes --open.
- **Related settings** `server_options.open`
