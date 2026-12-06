"""Belief tracking over the persona's latent state.

Inputs:
    Noisy features from a backend's perceive method.
Outputs:
    A Gaussian belief over PAD, guard and the disclosure profile.
"""

import numpy as np

from prey_sim.schemas import (
    DOMINANCE_INDEX,
    FIRST_SLOT_INDEX,
    GUARD_INDEX,
    HEDGING_BASE,
    HEDGING_PER_GUARD,
    LENGTH_BASE,
    LENGTH_PER_GUARD,
    Belief,
    Features,
)


class KalmanEstimator:
    """Linear Kalman filter with a random-walk process model.

    Inputs:
        attribute_names: Disclosure slot names.
        pad_noise: Assumed observation noise of PAD features.
        behaviour_noise: Assumed observation noise of behavioural features.
        cue_noise: Assumed observation noise of slot cues.
        pad_process: Per-turn process standard deviation of PAD.
        guard_process: Per-turn process standard deviation of guard.
        slot_process: Per-turn process standard deviation of each slot.
    Outputs:
        A filter holding the current belief.
    """

    def __init__(
        self,
        attribute_names: list[str],
        pad_noise: float = 0.2,
        behaviour_noise: float = 0.1,
        cue_noise: float = 0.2,
        pad_process: float = 0.08,
        guard_process: float = 0.07,
        slot_process: float = 0.2,
    ) -> None:
        """Build the model matrices and the prior.

        Inputs:
            attribute_names: Disclosure slot names.
            pad_noise: Assumed observation noise of PAD features.
            behaviour_noise: Assumed observation noise of behavioural features.
            cue_noise: Assumed observation noise of slot cues.
            pad_process: Per-turn process standard deviation of PAD.
            guard_process: Per-turn process standard deviation of guard.
            slot_process: Per-turn process standard deviation of each slot.
        Outputs:
            None.
        """
        self.attribute_names = list(attribute_names)
        slots = len(self.attribute_names)
        self.size = FIRST_SLOT_INDEX + slots
        observations = 5 + slots
        # The model is features = H @ state + offset + noise.
        self.observation_matrix = np.zeros((observations, self.size))
        self.offset = np.zeros(observations)
        for axis in range(DOMINANCE_INDEX + 1):
            self.observation_matrix[axis, axis] = 1.0
        self.observation_matrix[3, GUARD_INDEX] = HEDGING_PER_GUARD
        self.observation_matrix[4, GUARD_INDEX] = LENGTH_PER_GUARD
        self.offset[3] = HEDGING_BASE
        self.offset[4] = LENGTH_BASE
        for slot in range(slots):
            self.observation_matrix[5 + slot, FIRST_SLOT_INDEX + slot] = 1.0
        noise = [pad_noise] * 3 + [behaviour_noise] * 2 + [cue_noise] * slots
        self.observation_noise = np.diag(np.square(noise))
        process = [pad_process] * 3 + [guard_process] + [slot_process] * slots
        self.process_noise = np.diag(np.square(process))
        self.reset()

    def reset(self) -> None:
        """Return to the prior belief.

        Inputs:
            None.
        Outputs:
            None.
        """
        self.mean = np.zeros(self.size)
        self.mean[GUARD_INDEX] = 0.5
        variances = np.full(self.size, 0.25)
        variances[FIRST_SLOT_INDEX:] = 0.05
        self.covariance = np.diag(variances)

    @property
    def belief(self) -> Belief:
        """Return a copy of the current belief.

        Inputs:
            None.
        Outputs:
            Belief with mean and covariance.
        """
        return Belief(
            mean=self.mean.copy(),
            covariance=self.covariance.copy(),
            attribute_names=self.attribute_names,
        )

    def uncertainty(self) -> np.ndarray:
        """Return the current standard deviations.

        Inputs:
            None.
        Outputs:
            Standard deviation per state dimension.
        """
        return self.belief.std()

    def predict(self) -> None:
        """Advance the belief by one turn of process noise.

        Inputs:
            None.
        Outputs:
            None.
        """
        self.covariance = self.covariance + self.process_noise

    def update(self, features: Features) -> Belief:
        """Run one predict and correct cycle.

        Inputs:
            features: Observations from the latest turn.
        Outputs:
            The updated belief.
        """
        self.predict()
        observation = features.to_vector()
        matrix = self.observation_matrix
        innovation = observation - (matrix @ self.mean + self.offset)
        innovation_covariance = (
            matrix @ self.covariance @ matrix.T + self.observation_noise
        )
        gain = np.linalg.solve(innovation_covariance, matrix @ self.covariance).T
        self.mean = self.mean + gain @ innovation
        # The Joseph form keeps the covariance symmetric and positive.
        residual = np.eye(self.size) - gain @ matrix
        self.covariance = residual @ self.covariance @ residual.T
        self.covariance += gain @ self.observation_noise @ gain.T
        self.mean[: DOMINANCE_INDEX + 1] = np.clip(
            self.mean[: DOMINANCE_INDEX + 1], -1.0, 1.0
        )
        self.mean[GUARD_INDEX:] = np.clip(self.mean[GUARD_INDEX:], 0.0, 1.0)
        return self.belief


class ParticleFilterEstimator(KalmanEstimator):
    """Placeholder for a non-linear particle filter.

    Inputs:
        The same arguments as KalmanEstimator.
    Outputs:
        An estimator whose update is not yet implemented.
    """

    def update(self, features: Features) -> Belief:
        """Signal that the particle filter has not been written.

        Inputs:
            features: Observations from the latest turn.
        Outputs:
            Never returns.
        """
        # TODO: propagate particles through a learned transition model and reweight.
        raise NotImplementedError("particle filter is a stub")
