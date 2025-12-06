import warnings

import numpy as np
from utils import functions as Func
from prior.Prior import Prior
class NestedFunctions (Prior):
    """
    Regulates nesting for a group of tokens. Enforcing that any token in [functions] can only have up to [max_nesting]
    ancestors listed in [functions].
    """
    def __init__(self, library, programs, functions, max_nesting = 1):
        """
        Enforcing that [functions] can not be nested or only up to max_nesting level.
        Parameters
        ----------
        library : library.Library
        programs : program.VectPrograms
        functions : list of str
            List of tokens' names which's nesting will be forbidden.
        max_nesting : int
            Max level of nesting allowed. By default = 1, no nesting allowed.
        """
        # -------- ASSERTIONS --------

        # functions argument ---
        functions = np.array(functions)
        err_msg = "Argument functions should be a list of strings, not %s."%(functions)
        assert len(functions.shape) == 1 and functions.dtype.char == "U", err_msg
        err_msg = "Some tokens given in argument functions: %s are not in the library of tokens: %s" \
                  % (functions, library.lib_name)
        assert np.isin(functions, library.lib_name).all(), err_msg

        # max_nesting argument ---
        err_msg = "Argument max_nesting should be an int >= 1."
        assert isinstance(max_nesting, int) and max_nesting >= 1, err_msg

        # -------- ARGUMENTS HANDLING --------

        Prior.__init__(self, library, programs)

        # functions ---
        # Working with tokens' idx in the library instead of their name
        self.functions = np.array([self.lib.lib_name_to_idx[tok_name] for tok_name in functions])
        self.n_functions = len(self.functions)

        # max_nesting ---
        self.max_nesting = max_nesting

        # ---- ANCESTOR RELATIONSHIP PARAMETERS ----

        # Max number of ancestors
        self.max_n_ancestors = self.progs.max_time_step

        # Method of programs returning ancestors of token at step (and filling non-existing relatives with
        # self.lib.invalid_idx).
        self.get_ancestors_idx = lambda step: self.progs.get_ancestors_idx_of_step (
            step, no_ancestor_idx_filler = self.lib.invalid_idx)               # Returns (batch_size, max_n_ancestors)

        # ---- PRIOR TEMPLATES ----

        # Vector of prior for one prog : no restrictions for next token choice
        allow_all_prior = np.ones(shape=self.lib.n_choices, dtype=float)                                                 # (lib.n_choices)

        # Vector of prior for one prog : forbidding [functions] for next token choice
        forbid_functions_prior = np.ones(shape=self.lib.n_choices, dtype=float)                                          # (lib.n_choices)
        forbid_functions_prior[self.functions] = 0                                                                       # (n_functions,)

        # Both template of priors in one array so it is ready to be sliced with mask of True, False depending on prog
        self.template_prior = np.array([forbid_functions_prior, allow_all_prior])                                        # (2, lib.n_choices)

    def __call__(self):

        # Getting idx in the lib of ancestors
        ancestors_idx = self.get_ancestors_idx(step=self.progs.curr_step)                                            # (batch_size, max_n_ancestors)

        # Counts of ancestors in a complete lib (including dummy, invalid etc.) size vector for each prog of batch
        counts_ancestors = self.progs.count_tokens_idx(ancestors_idx)                                                # (batch_size, lib.n_library)

        # Number of ancestors that are part of [functions] for each prog in batch
        nesting_level = counts_ancestors[:, self.functions].sum(axis=1)                                              # (batch_size,)

        # mask : is prog allowed to continue with tokens of type [functions]
        mask_allow = nesting_level < self.max_nesting                                                                # (batch_size,)

        # Slicing array containing two cases (continuing with all tokens allowed or forbidding those in [functions])
        mask_prob = self.template_prior[mask_allow.astype(int)]                                                      # (batch_size, lib.n_choices)

        return mask_prob

    def __repr__(self):
        if self.max_nesting == 1:
            repr = "NestedFunctions (tokens = %s, nesting forbidden)" \
               % (self.lib.lib_name[self.functions],)
        else:
            repr = "NestedFunctions (tokens = %s, max nesting level = %i)" \
               % (self.lib.lib_name[self.functions], self.max_nesting,)
        return repr


class NestedTrigonometryPrior(Prior):
    """
    Regulates nesting of trigonometric functions listed in functions.TRIGONOMETRIC_OP. Enforcing that any trigonometric
    function can only have up to [max_nesting] ancestors that also are trigonometric functions.
    """
    def __init__(self, library, programs, max_nesting = 1):
        """
        Enforcing that trigonometric functions can not be nested or only up to max_nesting level.
        Parameters
        ----------
        library : library.Library
        programs : program.VectPrograms
        max_nesting : int
            Max level of nesting allowed. By default = 1, no nesting allowed.
        """
        Prior.__init__(self, library, programs)

        # Considering tokens in library that are declared as trigonometric functions in Func.TRIGONOMETRIC_OP
        trigonometric_functions = []
        for name in self.lib.lib_name:
            if name in Func.TRIGONOMETRIC_OP:
                trigonometric_functions.append(name)
        self.trigonometric_functions = np.array(trigonometric_functions)

        # max_nesting
        self.max_nesting = max_nesting

        # Is this prior active
        self.active = True

        # If no trigonometric functions detected.
        if len(self.trigonometric_functions) == 0:
            warnings.warn("No trigonometric functions detected, no prior from %s" % (self))
            self.active = False
        # Using NestedFunctions prior
        else:
            self.prior = NestedFunctions (library = self.lib, programs = self.progs,
                                          functions   = self.trigonometric_functions,
                                          max_nesting = max_nesting)

    def __call__(self):
        if self.active:
            mask_prob = self.prior()              # (batch_size, lib.n_choices)
        else:
            mask_prob = self.get_default_mask_prob()  # (batch_size, lib.n_choices)
        return mask_prob

    def __repr__(self):
        if self.max_nesting == 1:
            repr = "NestedTrigonometryPrior (tokens = %s, nesting forbidden)" \
               % (self.trigonometric_functions,)
        else:
            repr = "NestedTrigonometryPrior (tokens = %s, max nesting level = %i)" \
               % (self.trigonometric_functions, self.max_nesting,)
        return repr

