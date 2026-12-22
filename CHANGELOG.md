# SNNUtils changelog

## 1.2.0

Requires SNNModels 2.6.3.

Bugfixes (results change for sequences and stimuli that reach a few hundred seconds).

- **Positions of the elements of a sequence.** `sign_intervals` added the element durations in `Float32`, and
  `generate_sequence`, `to_sequence` and `sequence_end` did the same for onsets, offsets and total length, so the stimulus
  windows and the decoding times drifted from the intended grid. With 62.3 ms phonemes the end of a `sign_intervals`
  interval is 59 ms late at 600 s and 696 ms early at 2100 s, and wrong by more than half a step (0.05 ms at
  `dt = 0.1 ms`, 0.0625 ms at `0.125 ms`) from 23 s (13 s for 33.3 ms phonemes); the onsets and offsets of the sequence
  matrix are wrong by that much from 45 s. With integer or dyadic durations (50 ms, 12.5 ms) the sums are exact until they reach 2^23 to 2^25 ms (2.3 to 9.3 h),
  and `sign_intervals` is 35 min off after 24 h of 50 ms elements. Durations are now summed in `Float64` (compensated
  sum), and a `Float32` duration is read as the decimal that was written (`62.3f0` is `62.3`).
- **Spike times and intervals of SpikeTimit stimuli.** `spiketime_parameter`, `ms_intervals` and `label_intervals` rounded
  times to `Float32`, which is coarser than 0.1 ms beyond 2^20 ms (1049 s) and than 0.25 ms beyond 2^21 ms: at 2100 s,
  50 to 60 % of the spike times (at `dt = 0.125` and `0.1 ms`) moved by more than half a step. They keep `Float64`.
- `score_spikes` bins the spikes of the population (`bin_spiketimes(pop; interval)`), which uses the exact times when SNNModels
  records spikes in `Float64`; with `Float32` times 0.3 % of the spikes fall in the wrong 10 ms bin at 600 s, 1.1 % at 2100 s,
  4.9 % at 3 h and 50 % at 24 h (unchanged with SNNModels 2.6.2, whose spike record is `Float32`). The bin edges and the decoding
  times are `Float64`.
- `seq_bioseq` adds the epoch durations in `Float64`; the epoch boundaries and the sample times of
  `store_activity_data` are `Float64`.

Changed (types).

- `sign_intervals`, `all_intervals`, `ms_intervals`, `label_intervals` return `Vector{Vector{Float64}}`; the duration, onset and
  offset rows of `generate_sequence` / `to_sequence`, `sequence_end` and the `timestamps` of `seq_bioseq` are `Float64`;
  `spiketime_parameter` returns a `SpikeTimeStimulusParameter{Vector{Float64},Vector{Int}}` (built with the keyword constructor
  and `delay` added in `Float64`). `to_snn_spiketimes` returns `Vector{Vector{Float64}}` (it was `Float32`); `isa SNNModels.Spiketimes` needs SNNModels 2.6.3.
- `merge_intervals`, `time_in_interval` and `start_interval` accept `Float32` and `Float64` intervals (`merge_intervals`
  returns the element type of its input).
- The keys of the `labels.h5` written by `store_activity_data` are the onsets rounded to 6 decimals.

Works with SNNModels 2.6.2, whose `SpikeTimeStimulus` and `PoissonInterval` accept `Float64` lists (`PoissonInterval` converts the intervals to
`Float32`), and with versions that keep `Float64` times.

## 1.1.0

New submodule `SNNUtils.SpikeTimit` (`using SNNUtils.SpikeTimit`): reader of the Spike TIMIT corpus,
migrated from the unregistered SpikeTimit.jl 0.1. No change to the 1.0 API; `SNNUtils` exports only
the new name `SpikeTimit`.

- Reads TIMIT transcriptions, the dictionary and the BAE (`.mat`) and cochlea (`.npz`) spike files;
  extracts, post-processes and stacks word inputs; converts them to SNNModels stimuli
  (`spiketime_parameter`, Float32 ms) and SNNUtils sequences (`to_sequence`, `label_intervals`).
  Corpus location from arguments or `ENV["SPIKETIMIT_PATH"]`; constants in `SpikeTimitConfig`.
- MAT is a weak dependency: the extension `SNNUtilsMATExt` (loaded by `using MAT`) reads the BAE files.
- **[DEPRECATED] Python TIMIT tools.** The Python tools of SpikeTimit.jl (`TIMIT_loader/`: DataFrame of the TIMIT sentences and librosa CQT spectra per word and phone, used by the spectra example through PythonCall) are not part of SNNUtils and are not maintained (unclear licence); SNNUtils has no replacement for these functions. The last copy is the `TIMIT_loader/` folder of the archived SpikeTimit.jl repository.
- Fixes with respect to SpikeTimit.jl: dialect parsed from the speaker's parent directory, not from any
  `dr*` component of the absolute path; `ft_dt` keeps all neurons of 3 or more equal time steps and no
  longer mutates its input; `get_word_spikes` requires `encoding` and works with a vector of words;
  `get_spikes_in_interval` dispatches on its argument types (single sample + intervals no longer returns
  garbage); `get_ordered_spikes` without `ids` no longer throws `UndefVarError`.
- Behaviour changes: `create_dataset` stores `words`/`phones` as `Transcription{Float64}` (`signs`,
  `intervals`) instead of n x 3 matrices; `select_words` samples sentences without replacement by default
  (`replace = true` restores the old rule) with an explicit `rng`; `get_ordered_spikes` takes
  `silence_time` and `shift` in seconds (the `unit` keyword is removed).
- Remove the old SpikeTimit.jl package from environments that load SNNUtils (name clash).

## 1.0.1

- `score_spikes` gets a `window = 100` keyword (ms): the counting window is `offset_time .+ (0:window) .+ delay`;
  `window <= 0` throws `ArgumentError`. The default reproduces the previous outputs.
- `score_spikes` records the spikes over `0:10ms:(maximum(offset_times) + max_delay + window)` (previously
  `0:10ms:(offset_times[end] + 100ms)`, which is the recording range, not the window). Old outputs change only when
  the counted bins extend past `offset_times[end] + 100`: delay > 10 ms (the bin with left edge `offset + 100` is the
  last one recorded before), or `delay = nothing`, which tests delays up to 100. The affected presentations are the
  last one(s) (those whose window end exceeds `offset_times[end] + 100`), whose window was truncated, i.e. the missing
  bins counted zero. Delays <= 10 ms, and any window ending before `offset_times[end] + 100`, are bit-identical.

## 1.0.0

Requires SNNModels 2 (compat `SNNModels = "2"`); first 1.x release (previous registered version 0.2.10).

- Weight analysis reads plastic weights through `plasticity_value`, and builds the synapse transpose arrays
  (`ensure_transpose!`) before reading `J`/`index`, which are lazy in SNNModels 2.
- Removed code that no module included (stale parameter sets and analysis files: `analysis/{EI_balance, base,
  import_data, membrane, performance, populations, protocols, rates}`, `models/{connections, dendrite_STM,
  duarte2019, lkd2014, models, mongillo_WM2008, quaresima2022, quaresima2023, quaresima_2024_updown,
  learning/structs}`, `stimuli/balance_EI/load`). They were not loaded in 0.2.10 either; restore from git
  history if needed.
- Dependencies removed: Dates, Interpolations, JLD2, Requires, Printf, Serialization, BSON, ThreadTools,
  Distributions, LinearAlgebra, Tables, ScientificTypes (unused).
