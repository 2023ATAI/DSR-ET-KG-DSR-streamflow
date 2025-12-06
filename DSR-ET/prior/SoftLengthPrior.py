import numpy as np

from prior.Prior import Prior

class SoftLengthPrior (Prior):
    """
    Soft prior that encourages programs to have a length close to length_loc.
    Before loc: scales terminal token probabilities by gaussian where dangling == 1 (ie. programs that might finish
    next step). After loc: scales non-terminal token probabilities by gaussian.
    """

    def __init__(self, library, programs, length_loc, scale):
        """
        Parameters
        ----------
        library : library.Library
        programs : program.VectPrograms
        length_loc : float
            Desired length of programs.
        scale : float
            Scale of gaussian used as  prior.
        """
        # Assertions
        try: length_loc = float(length_loc)
        except ValueError:" length_loc must be cast-able to a float"
        try: scale = float(scale)
        except ValueError:" scale must be cast-able to a float"

        Prior.__init__(self, library, programs)
        # If we want length = 3, gaussian value must be max at step = 2 (ie. when generating token n°3)
        self.length_loc = length_loc
        # => step_loc = length_loc - 1
        self.step_loc = float(self.length_loc) - 1
        self.scale    = float(scale)
        # Value of gaussian at all steps
        steps = np.arange(0, self.progs.max_time_step + 1) # gaussian_vals[step_loc] = gaussian_vals[steps[step_loc]]
        self.gaussian_vals = np.exp(-(steps - self.step_loc) ** 2 / (2 * self.scale))
        # Is token of the library a terminal token : mask
        terminal_arity = 0
        self.mask_lib_is_terminal = (self.lib.get_choosable_prop("arity") == terminal_arity)

    def __call__(self):
        # Reset probs
        self.reset_mask_prob()
        # Progs having only one dummy (going to finish at next step if choosing a terminal token) : mask
        mask_one_dummy_progs = (self.progs.n_dangling == 1)
        # Before loc
        if self.progs.curr_step < self.step_loc:
            # Scale terminal token probs by gaussian where progs have only one dummy
            mask_scale_terminal = np.outer(mask_one_dummy_progs, self.mask_lib_is_terminal)
            self.mask_prob[mask_scale_terminal] *= self.gaussian_vals[self.progs.curr_step]
        # At loc: gaussian value = 1.
        # After loc
        elif self.progs.curr_step > self.step_loc:
            # Scale non-terminal tokens probs by gaussian
            self.mask_prob[:, np.logical_not(self.mask_lib_is_terminal)] *= self.gaussian_vals[self.progs.curr_step]
        return self.mask_prob

    def __repr__(self):
        return "SoftLengthPrior (length_loc = %i, scale = %i)"%(self.length_loc, self.scale)
