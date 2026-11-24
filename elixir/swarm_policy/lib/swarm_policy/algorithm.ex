defmodule SwarmPolicy.Algorithm do
  @moduledoc """
  The trained policy as a movement algorithm with the callbacks of
  `Simulator.Algorithm` from the Elixir Swarm Simulator.

  It does not declare `@behaviour Simulator.Algorithm` because this project
  does not depend on the simulator; the callbacks have the same names, inputs
  and outputs, so the module can be copied into `lib/simulator/algorithms/impl/`
  and registered there.

  What it needs in the agent state besides the system keys:

    * `:policy_path` - the exported `.onnx` file.
    * `:observation` - the drone's 307 observation values, built as
      `swarm_env.observations.ObservationBuilder` builds them in Python.

  The simulator does not build that observation yet: it is 2D, has no
  altitude, roofs, camera band or intruders, and its radio range is 50
  instead of 150. Producing it is the part left to port; until then the
  observation comes from outside (see `test/parity_test.exs`).
  """

  @doc """
  Moves the drone by the policy's action. With a 2D position the vertical
  part of the action is dropped.
  """
  def compute_step(%{position: position, policy_path: path, observation: observation} = state) do
    [action] = path |> SwarmPolicy.cached() |> SwarmPolicy.act(observation) |> Nx.to_list()
    {dx, dy, dz} = SwarmPolicy.displacement(action)

    moved = %{position | x: position.x + dx, y: position.y + dy}
    moved = if Map.has_key?(position, :z), do: %{moved | z: position.z + dz}, else: moved

    {moved, Map.put(state, :last_action, action)}
  end

  def format_state(algo_state) do
    fields =
      case Map.get(algo_state, :last_action) do
        [ax, ay, az] ->
          [%{label: "Action", value: "#{fmt(ax)}, #{fmt(ay)}, #{fmt(az)}", type: "text"}]

        _ ->
          []
      end

    %{detail_fields: fields, overlay: nil}
  end

  defp fmt(value), do: :erlang.float_to_binary(value, decimals: 2)
end
