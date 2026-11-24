# Time per policy call through Ortex, for one drone and for the whole swarm.
#
#     mix run bench/latency.exs
dir = Path.expand("../priv/p4", __DIR__)
info = dir |> Path.join("parity.json") |> File.read!() |> JSON.decode!()

observations =
  dir
  |> Path.join("observations.f32")
  |> File.read!()
  |> Nx.from_binary(:f32)
  |> Nx.reshape({info["samples"], info["observation_size"]})

policy = SwarmPolicy.load(Path.join(dir, "policy.onnx"))
runs = 2000

measure = fn batch ->
  input = Nx.slice_along_axis(observations, 0, batch, axis: 0)
  for _ <- 1..100, do: SwarmPolicy.act(policy, input)

  # The clock is too coarse on Windows (~100 us) to time single calls, so the
  # whole loop is timed and divided.
  {total, _} = :timer.tc(fn -> for _ <- 1..runs, do: SwarmPolicy.act(policy, input) end)
  per_call = total / runs

  IO.puts(
    "batch #{String.pad_leading(to_string(batch), 2)}: " <>
      "#{Float.round(per_call, 1)} us per call, #{Float.round(per_call / batch, 1)} us per drone"
  )
end

IO.puts("#{runs} calls each, after 100 warm-up calls")
Enum.each([1, 4, 16], measure)
