defmodule SwarmPolicy.ParityTest do
  @moduledoc """
  The policy run through Ortex must act like Stable-Baselines3 on real
  observations recorded in Python by `scripts/export_parity_set.py`.
  """
  use ExUnit.Case, async: true

  @dir Path.expand("../priv/p4", __DIR__)
  @tolerance 1.0e-5

  setup_all do
    info = @dir |> Path.join("parity.json") |> File.read!() |> JSON.decode!()
    n = info["samples"]
    obs_size = info["observation_size"]

    observations = read_f32(Path.join(@dir, "observations.f32"), {n, obs_size})
    actions = read_f32(Path.join(@dir, "actions.f32"), {n, 3})
    policy = SwarmPolicy.load(Path.join(@dir, "policy.onnx"))

    %{policy: policy, observations: observations, actions: actions, n: n}
  end

  test "every recorded action matches SB3", ctx do
    got = SwarmPolicy.act(ctx.policy, ctx.observations)
    assert Nx.shape(got) == {ctx.n, 3}

    error = got |> Nx.subtract(ctx.actions) |> Nx.abs() |> Nx.reduce_max() |> Nx.to_number()
    IO.puts("\n  #{ctx.n} observations, max abs error vs SB3: #{error}")
    assert error < @tolerance
  end

  test "one drone at a time gives the same action as the batch", ctx do
    for i <- [0, 1, 2, 3, div(ctx.n, 2), ctx.n - 1] do
      single = SwarmPolicy.act(ctx.policy, Nx.to_list(ctx.observations[i]))
      error = single[0] |> Nx.subtract(ctx.actions[i]) |> Nx.abs() |> Nx.reduce_max()
      assert Nx.to_number(error) < @tolerance
    end
  end

  test "compute_step moves the drone by action times step size", ctx do
    state = %{
      position: %{x: 100.0, y: 200.0, z: 50.0},
      policy_path: Path.join(@dir, "policy.onnx"),
      observation: Nx.to_list(ctx.observations[0])
    }

    {moved, new_state} = SwarmPolicy.Algorithm.compute_step(state)
    [ax, ay, az] = Nx.to_list(ctx.actions[0])

    assert_in_delta moved.x, 100.0 + 5.0 * ax, 1.0e-4
    assert_in_delta moved.y, 200.0 + 5.0 * ay, 1.0e-4
    assert_in_delta moved.z, 50.0 + 5.0 * az, 1.0e-4
    assert %{detail_fields: [%{label: "Action"}]} = SwarmPolicy.Algorithm.format_state(new_state)
  end

  test "a 2D position stays 2D", ctx do
    state = %{
      position: %{x: 100.0, y: 200.0},
      policy_path: Path.join(@dir, "policy.onnx"),
      observation: Nx.to_list(ctx.observations[0])
    }

    {moved, _} = SwarmPolicy.Algorithm.compute_step(state)
    assert Map.keys(moved) |> Enum.sort() == [:x, :y]
  end

  defp read_f32(path, shape) do
    path |> File.read!() |> Nx.from_binary(:f32) |> Nx.reshape(shape)
  end
end
