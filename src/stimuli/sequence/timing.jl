"""
Millisecond arithmetic for the timed sequences of SNNUtils.

Purpose: durations are given as `Float32` (the library unit `ms` is a `Float32`), but the
position of an element in a sequence is the sum of the durations of all elements before it.
A `Float32` running sum has a rounding error that grows with the position, so the helpers
here sum in `Float64`.

Inputs: durations (ms) of any `Real` type.
Outputs: `Float64` durations and cumulative times (ms).

These helpers are internal; the public functions that use them are in `sequence.jl`,
`bioseq/import_bioseq.jl` and `spiketimit/convert.jl`.
"""

# ---------------------------------------------------------------------------------------
# Conversion of one duration
# ---------------------------------------------------------------------------------------

"""
    _ms(x) -> Float64

Duration or time `x` (ms) as `Float64`. A `Float32` is read as the decimal the user wrote:
`62.3f0` gives `62.3` (the shortest decimal that rounds to the same `Float32`), not
`62.29999923706055`; otherwise a sequence of a million such elements would be 0.76 ms
short. Integer-valued and `Float64` inputs are converted exactly.
"""
_ms(x::Float64) = x
_ms(x::Float32) = isinteger(x) ? Float64(x) : parse(Float64, string(x))
_ms(x::Real) = Float64(x)

# ---------------------------------------------------------------------------------------
# Cumulative sums
# ---------------------------------------------------------------------------------------

"""
    _cumulative_ms(durations) -> Vector{Float64}

End time (ms) of every element of `durations`, accumulated in `Float64` with compensated
(Neumaier) summation: a plain `Float64` running sum of a million equal durations is 1e-3 ms off
at 24 h because every addition rounds the same way. The onset of element `k` is the end of
element `k - 1` (0 for the first).
"""
function _cumulative_ms(durations)
    ends = Vector{Float64}(undef, length(durations))
    total = 0.0
    compensation = 0.0                 # rounding error of `total`, carried to the next element
    for (k, duration) in enumerate(durations)
        x = _ms(duration)
        t = total + x
        compensation += abs(total) >= abs(x) ? (total - t) + x : (x - t) + total
        total = t
        ends[k] = total + compensation
    end
    return ends
end

# Onsets (ms) of the elements whose end times are `ends`.
_onsets_from_ends(ends::AbstractVector{Float64}) = [0.0; ends[1:(end - 1)]]
