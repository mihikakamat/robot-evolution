import attrs

@attrs.define(frozen=True)
class PolicySettings:
    class_name: str = "ActorCritic"
    activation: str = "elu"
    actor_obs_normalization: bool = False
    critic_obs_normalization: bool = False
    actor_hidden_dims: tuple[int, ...] = (256, 256)
    critic_hidden_dims: tuple[int, ...] = (256, 256)
    init_noise_std: float = 1.0
    noise_std_type: str = "log"  # 'scalar' or 'log'
    state_dependent_std: bool = False

@attrs.define(frozen=True)
class AlgorithmSettings:
    class_name: str = "PPO"
    # Training
    learning_rate: float = 0.0003
    num_learning_epochs: int = 5
    num_mini_batches: int = 4  # mini batch size = num_envs * num_steps / num_mini_batches
    schedule: str = "fixed"  # adaptive, fixed
    # Value function
    value_loss_coef: float = 1.0
    clip_param: float = 0.2
    use_clipped_value_loss: bool = True
    # Surrogate loss
    desired_kl: float = 0.01
    entropy_coef: float = 0.0
    gamma: float = 0.99
    lam: float = 0.95
    max_grad_norm: float = 1.0
    # Miscellaneous
    normalize_advantage_per_mini_batch: bool = False

@attrs.define(frozen=True)
class RunnerSettings:
    class_name: str = "OnPolicyRunner"
    num_steps_per_env: int = 24
    max_iterations: int = 1500
    seed: int = 1
    obs_groups: dict = {"policy": ["policy"], "critic": ["policy"]}

    save_interval: int = 50
    experiment_name: str = "walking_experiment"
    run_name: str = ""

    logger: str = "tensorboard"
    neptune_project: str = "legged_gym"
    wandb_project: str = "legged_gym"

    policy: PolicySettings = PolicySettings()
    algorithm: AlgorithmSettings = AlgorithmSettings()  
    # TODO: add symmetry cfg
