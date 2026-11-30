import numpy as np

from ..layer import LandUseLayer, RegionsLayer
from ..layer._proba_layer import create_proba_layer
from ..tools._console import title_heading
from ._allocator import Allocator


class Unbiased(Allocator):
    """
    Unbiased method.

    Parameters
    ----------
    update_P_Y : bool, default=True
        If ``True``, P(Y) is updated at each iteration.

    n_allocation_try : int, default=10**3
        Maximum number of iterations.

    verbose : int, default=0
        Verbosity level.

    verbose_heading_level : int, default=1
        Verbose heading level for markdown titles. If ``0``, no markdown title are printed.
    """

    def __init__(
        self,
        calibrator=None,
        threshold_update_P_Y=0,
        n_try=10**3,
        verbose=0,
        verbose_heading_level=1,
    ):

        self.threshold_update_P_Y = threshold_update_P_Y
        self.n_try = n_try

        super().__init__(
            calibrator=calibrator,
            verbose=verbose,
            verbose_heading_level=verbose_heading_level,
        )

    def allocate(
        self,
        luc_layer: LandUseLayer,
        tm,  # REPAIR 1: signature of the working version (tm, features, mask), as UnbiasedMonoPixel
        features=None,
        luc_layer_origin: LandUseLayer = None,
        mask: RegionsLayer = None,
    ):
        """
        allocation. luc_layer_data and luc_layer_origin_data are ndarrays only.
        """
        if self.verbose > 0:
            print(title_heading(self.verbose_heading_level) + "Unbiased Allocation")

        if luc_layer_origin is None:
            luc_layer_origin = luc_layer.copy()

        if features is None:
            features = self.calibrator.features

        initial_state = self.calibrator.initial_state
        final_states = list(self.calibrator.final_states)  # REPAIR 2: tpe.get_final_states() is commented out in Bayes

        final_states_id = {
            final_state: final_states.index(final_state) for final_state in final_states
        }
        P_v = np.array(
            [
                tm.get(int(initial_state), int(final_state))
                for final_state in final_states
            ]
        )

        n_try = 0

        J = luc_layer_origin.get_J(state=initial_state, regions_layer=mask)  # REPAIR 3: LandUseLayer API renamed mask -> regions_layer
        X = luc_layer_origin.get_Z(J=J, evs=features)  # REPAIR 3: LandUseLayer API renamed get_X(features) -> get_Z(evs)

        X = self.calibrator.feature_selector.transform(X)

        # for the first iteration, P_Y and P_Y__v are estimated
        P_Y = None
        P_Y__v = None

        keep_allocate = True

        n_used = 0
        n_used_max = len(J) * self.threshold_update_P_Y

        while keep_allocate and n_try < self.n_try:
            keep_allocate = False

            n_try += 1

            P_v_patches = P_v.copy()
            P_v_patches /= self.calibrator.patchers.area_mean(final_states=final_states)

            # compute transition probabilities
            # if P_Y and P_Y__v are None, they are estimated
            # REPAIR 4: Bayes.transition_probabilities() is now Bayes.compute(), which no longer
            # takes J nor returns final_states (columns stay in calibrator.final_states order)
            P, P_Y, P_Y__v = self.calibrator.tpe.compute(
                Y=X,
                P_v=P_v_patches,
                P_Y=P_Y,
                P_Y__v=P_Y__v,
                return_P_Y=True,
                return_P_Y__v=True,
            )

            if n_try == 1:
                proba_layer = create_proba_layer(
                    J=J,
                    P=P,
                    final_states=final_states,
                    shape=luc_layer.shape,
                    geo_metadata=luc_layer.geo_metadata,
                )

            # pivot
            J_pivot, V_pivot = self._sample_pivot(
                J=J, P=P, final_states=final_states, shuffle=True
            )

            # convert P_v to a number of pixels
            P_v *= len(J)
            J_used = []
            for i in range(J_pivot.size):
                final_state = V_pivot[i]
                s, J_used_i = self.calibrator.patchers[final_state].allocate(
                    lul=luc_layer,  # REPAIR 5: Patcher.allocate(lul, lul_origin, j, proba_layer)
                    lul_origin=luc_layer_origin,
                    j=J_pivot[i],
                    proba_layer=proba_layer.get_proba(final_state),
                )

                if s > 0:  # allocation succeed
                    P_v[final_states_id[final_state]] -= s
                else:
                    keep_allocate = True

                J_used += J_used_i
                n_used += len(J_used_i)

                if n_used >= n_used_max:
                    break

            # convert back P_v to a probability
            P_v /= len(J)

            # update J
            idx = ~np.isin(J, J_used)

            # if necessary, upate P_Y by setting it to None
            # else, the unused pixels are selected
            if n_used >= n_used_max:
                P_Y = None
                # set new threshold parameters
                # according to the new set of pixels
                n_used = 0
                n_used_max = idx.sum() * self.threshold_update_P_Y
                keep_allocate = True
            else:
                P_Y = P_Y[idx]

            # unused pixels are selected for P_Y__v
            # no updates are needed, the estimation is the same !
            P_Y__v = P_Y__v[idx]

            # finally, unused pixels are selected for J and X
            X = X[idx]
            J = J[idx]

        return (luc_layer, proba_layer)
