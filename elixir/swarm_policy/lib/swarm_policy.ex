defmodule SwarmPolicy do
  @moduledoc """
  Runs a policy trained in Python (Stable-Baselines3 PPO, exported to ONNX by
  `scripts/export_parity_set.py` or `scripts/export_onnx.py`) through Ortex.

  The model is one drone's decision function:

      input   "observation"  f32[batch, observation_size]   in [-1, 1]
      output  "action"       f32[batch, 3]                  in [-1, 1]

  The action is a normalised velocity in x, y, z. `displacement/2` scales it by
  the step size, as `SwarmWorld.step` does in Python.

  Several drones can be batched in one call: row `i` of the result is the
  action of row `i` of the input.
  """

  defstruct [:model, :path]

  @type t :: %__MODULE__{model: Ortex.Model.t(), path: String.t()}

  @doc "Step size per tick in x, y and z; `@step_size` of the Elixir `HeatmapWalk`."
  def step_size, do: 5.0

  @doc "Loads an exported policy."
  @spec load(Path.t()) :: t()
  def load(path) do
    path = to_string(path)
    %__MODULE__{model: Ortex.load(path), path: path}
  end

  @doc """
  Loads a policy once per path and keeps it in `:persistent_term`, so every
  drone process can share the same model.
  """
  @spec cached(Path.t()) :: t()
  def cached(path) do
    key = {__MODULE__, to_string(path)}

    case :persistent_term.get(key, nil) do
      nil ->
        policy = load(path)
        :persistent_term.put(key, policy)
        policy

      policy ->
        policy
    end
  end

  @doc """
  Actions for a batch of observations.

  Accepts an `Nx.Tensor` of shape `{n, observation_size}`, or a single
  observation as a flat list of numbers. Returns an `{n, 3}` tensor.
  """
  @spec act(t(), Nx.Tensor.t() | [number()]) :: Nx.Tensor.t()
  def act(%__MODULE__{model: model}, observations) do
    input =
      case observations do
        list when is_list(list) -> list |> Nx.tensor(type: :f32) |> Nx.reshape({1, :auto})
        tensor -> Nx.as_type(tensor, :f32)
      end

    {action} = Ortex.run(model, input)
    Nx.backend_transfer(action)
  end

  @doc "Displacement `{dx, dy, dz}` for one action `[ax, ay, az]`."
  @spec displacement([number()]) :: {float(), float(), float()}
  def displacement([ax, ay, az]) do
    step = step_size()
    {ax * step, ay * step, az * step}
  end
end
