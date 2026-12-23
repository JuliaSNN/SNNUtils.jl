# Times of sequences and SpikeTimit stimuli far from 0: the position of an element is a sum of
# durations and must stay exact (to rounding of Float64) at 600 s, 2100 s and 24 h.
using SNNUtils, SNNModels, Test
using SNNUtils.SpikeTimit
SNNModels.@load_units

# Sequence of `n` identical presentations of the word :AB (phonemes A, B), every element
# lasting `duration` ms; element k ends at k * duration (silence elements included).
function constant_duration_sequence(duration::Float32, n_presentations::Int)
    lexicon = get_lexicon([:AB], duration * ms)
    words = repeat([:AB, :AB, :_], n_presentations)
    phonemes = repeat([:A, :B, :_], n_presentations)
    seq = generate_sequence((; kwargs...) -> (words, phonemes, length(words)); lexicon)
    return seq, parse(Float64, string(duration))
end

@testset "sequence times far from 0" begin
    @testset "$(duration) ms elements, up to $(label)" for (duration, label, horizon_ms) in (
            (62.3f0, "2100 s", 2100e3), (33.3f0, "2100 s", 2100e3), (1003.7f0, "24 h", 86400e3))
        n_presentations = ceil(Int, horizon_ms / (3 * duration)) + 2
        seq, d = constant_duration_sequence(duration, n_presentations)
        S = seq.sequence
        n = size(S, 2)                      # silence element at both ends of the matrix
        ends = [k * d for k in 1:n]

        # offsets and onsets are the cumulative durations to Float64 rounding
        offsets = Float64.(S[seq.line_id.offset, :])
        onsets = Float64.(S[seq.line_id.onset, :])
        @test maximum(abs.(offsets .- ends)) < 1e-6
        @test onsets[2:end] == offsets[1:(end - 1)]
        @test onsets[1] == 0.0

        # intervals of a word: every end falls on the grid of elements
        intervals = sign_intervals(:AB, seq)
        positions = findall(==(:AB), S[seq.line_id.words, :])
        @test length(intervals) == length(positions)
        @test maximum(abs.([iv[2] for iv in intervals] .- ends[positions])) < 1e-6
        @test maximum(abs.([iv[1] for iv in intervals] .- (ends[positions] .- d))) < 1e-6

        # the two phonemes of one presentation touch exactly, so they merge into one interval
        merged = merge_intervals(intervals)
        @test length(merged) == n_presentations

        @test abs(sequence_end(seq) - n * d) < 1e-6
    end

    @testset "durations are read as decimals" begin
        @test SNNUtils._ms(62.3f0) == 62.3
        @test SNNUtils._ms(50f0) === 50.0
        @test SNNUtils._ms(7) === 7.0
        ends = SNNUtils._cumulative_ms(fill(62.3f0, 10^6))
        @test isapprox(ends[end], 62.3e6; atol = 1e-5)
    end

    @testset "interval helpers take Float32 and Float64" begin
        @test merge_intervals([[0.0, 1.0], [1.0, 2.0]]) == [[0.0, 2.0]]
        @test merge_intervals([[0f0, 1f0], [1f0, 2f0]]) isa Vector{Vector{Float32}}
        @test merge_intervals([[0.0, 1.0], [3.0, 4.0]]) isa Vector{Vector{Float64}}
        @test SNNUtils.time_in_interval(5.5, [[5.0, 6.0]]) && !SNNUtils.time_in_interval(6.5f0, [[5.0, 6.0]])
        @test SNNUtils.start_interval(5.5f0, [[5.0, 6.0]]) == 5.0 && SNNUtils.start_interval(7.0, [[5.0, 6.0]]) == -1
    end
end

@testset "SpikeTimit conversions keep 0.1 ms resolution at long times" begin
    # a spike 0.3 ms after 24 h, written in seconds as the SpikeTimit data are
    t_spike = 86400.0003
    train = [[t_spike], Float64[]]

    p = spiketime_parameter(train)
    @test p.spiketimes isa Vector{Float64}
    @test only(p.spiketimes) ≈ 86400000.3 atol = 1e-6                # Float32 gives 86400000
    @test only(p.neurons) == 1

    p = spiketime_parameter(train; delay = 0.1f0)                       # a Float32 delay is the decimal 0.1
    @test only(p.spiketimes) ≈ 86400000.4 atol = 1e-6

    q = spiketime_parameter((ft = [t_spike, 1.0], neurons = [[2], [1]]); delay = 5)
    @test isapprox(q.spiketimes, [1005.0, 86400005.3]; atol = 1e-6) && q.neurons == [1, 2]

    # transcription intervals
    t = Transcription([(86400.0001, 86400.2503)], ["that"])
    @test only(ms_intervals(t))[1] ≈ 86400000.1 atol = 1e-6
    @test only(label_intervals(t, "that"))[2] ≈ 86400250.3 atol = 1e-6

    # the format of to_snn_spiketimes is the Float64 Spiketimes of SNNModels; the 24 h spike keeps its value
    @test to_snn_spiketimes(train) isa SNNModels.Spiketimes
    @test only(to_snn_spiketimes(train)[1]) ≈ 86400000.3 atol = 1e-6

    # to_sequence: onsets of 24 h of 100 ms words add up exactly
    n_words = 864_000                       # 24 h of 100 ms words, no gap
    words = Transcription([((k - 1) * 0.1, k * 0.1) for k in 1:n_words], fill("w", n_words))
    phones = Transcription([((k - 1) * 0.1, k * 0.1) for k in 1:n_words], fill("p", n_words))
    seq = to_sequence((words = words, phones = phones); tail = 0.0)
    @test isapprox(sequence_end(seq), n_words * 100.0; atol = 1e-3)
    @test all(x -> x isa Float64, seq.sequence[seq.line_id.offset, :])
end
