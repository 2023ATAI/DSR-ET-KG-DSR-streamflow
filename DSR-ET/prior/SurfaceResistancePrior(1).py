import numpy as np

import configs.config
from prior.Prior import Prior


class SurfaceResistancePrior (Prior):
    """
    """

    def __init__(self, library, programs, max_depth, scale):
        # Initialize the Prior class with the provided library and programs
        Prior.__init__(self, library, programs)
        # Is token of the library a terminal token : mask
        terminal_arity = 0
        self.mask_lib_is_terminal = (self.lib.get_choosable_prop("arity") == terminal_arity)
        # self.targets_str = targets  # (n_constraints,)
        # self.n_constraints = len(self.targets_str)  # n_constraints <= n_choices
        # self.targets = np.array([self.lib.lib_name_to_idx[tok_name] for tok_name in self.targets_str])  # (n_constraints,)
        # Max number of occurrences allowed for each target
        self.mask_prob[:, :] = 1
        self.max_depth = max_depth
        self.mask_depth_B = np.full(shape=(self.progs.batch_size), fill_value=False, dtype=bool)
        self.not_op_mask = np.ones(shape=self.lib.lib_choosable_name.shape)
        self.not_op_mask[np.where(self.lib.arity > 0)] = 0
        # to determine at which step the resistance section has progressed
        self.C_step = 0
        self.scale = float(scale)
        # _________________________________________________________________________________________________________
        # Define names for sections related to energy absorption, atmosphere absorption, and resistance
        # X_GS_names = configs.config.X_GS_names

        # Create indices for tokens in each section
        # _________________________________________________________________________________________________________
        # self.indices_GS = np.array(np.where(np.isin(self.lib.lib_choosable_name, X_GS_names)))
        # self.GS_mask = np.zeros(shape=self.lib.lib_choosable_name.shape)
        # self.GS_mask[self.indices_GS] = 1
        # self.GS_mask[np.where(self.lib.arity > 0)] = 1

        X_F1_names = configs.config.X_F1_names
        self.indices_F1 = np.array(np.where(np.isin(self.lib.lib_choosable_name, X_F1_names)))
        self.F1_mask = np.zeros(shape=self.lib.lib_choosable_name.shape)
        self.F1_mask[self.indices_F1] = 1
        self.F1_mask[np.where(self.lib.arity > 0)] = 1

        X_F2_names = configs.config.X_F2_names
        self.indices_F2 = np.array(np.where(np.isin(self.lib.lib_choosable_name, X_F2_names)))
        self.F2_mask = np.zeros(shape=self.lib.lib_choosable_name.shape)
        self.F2_mask[self.indices_F2] = 1
        self.F2_mask[np.where(self.lib.arity > 0)] = 1

        X_F3_names = configs.config.X_F3_names
        self.indices_F3 = np.array(np.where(np.isin(self.lib.lib_choosable_name, X_F3_names)))
        self.F3_mask = np.zeros(shape=self.lib.lib_choosable_name.shape)
        self.F3_mask[self.indices_F3] = 1
        self.F3_mask[np.where(self.lib.arity > 0)] = 1

        X_F4_names = configs.config.X_F4_names
        self.indices_F4 = np.array(np.where(np.isin(self.lib.lib_choosable_name, X_F4_names)))
        self.F4_mask = np.zeros(shape=self.lib.lib_choosable_name.shape)
        self.F4_mask[self.indices_F4] = 1
        self.F4_mask[np.where(self.lib.arity > 0)] = 1

        self.F12_mask =  np.zeros(shape=self.lib.lib_choosable_name.shape)
        self.F12_mask[0] = 1


    def __call__(self):

        # Reset probs
        self.reset_mask_prob()
        # mask_depth = np.outer(np.where(self.progs.tokens.depth[:, self.progs.curr_step] > self.max_depth), np.where(self.progs.tokens.depth[:, self.progs.curr_step] !=self.lib.behavior_id[-1]))
        mask_depth = np.where((self.progs.tokens.depth[:, self.progs.curr_step] > self.max_depth) & (
                    self.progs.tokens.depth[:, self.progs.curr_step] != self.progs.tokens.default_depth))
        self.mask_depth_B[:] = False
        self.mask_depth_B[mask_depth] = True
        name2idx = self.lib.lib_name_to_idx
        # Define operators for each part of the PM formula.
        # "'/', 'PMc', 'add', 'sub', 'add', 'sub', 'gaa', '?', '1', 'Psy', 'delta'"
        if self.progs.curr_step == 0:
            self.mask_prob[:, :] = 0
            self.mask_prob[:, name2idx['div']] = 1
        elif self.progs.curr_step == 1:
            self.mask_prob[:, :] = 0
            self.mask_prob[:, name2idx['add']] = 1
        elif self.progs.curr_step == 2:
            self.mask_prob[:, :] = 0
            self.mask_prob[:, name2idx['mul']] = 1
        elif self.progs.curr_step == 3:
            self.mask_prob[:, :] = 0
            self.mask_prob[:, name2idx['delta']] = 1
        elif self.progs.curr_step == 4:
            self.mask_prob[:, :] = 0
            self.mask_prob[:,  name2idx['sub']] = 1
        elif self.progs.curr_step == 5:
            self.mask_prob[:, :] = 0
            self.mask_prob[:,  name2idx['Rn']] = 1
        elif self.progs.curr_step == 6:
            self.mask_prob[:, :] = 0
            self.mask_prob[:,  name2idx['G']] = 1
        elif self.progs.curr_step == 7:
            self.mask_prob[:, :] = 0
            self.mask_prob[:,  name2idx['mul']] = 1
        elif self.progs.curr_step == 8:
            self.mask_prob[:, :] = 0
            self.mask_prob[:,  name2idx['Cp']] = 1
        elif self.progs.curr_step == 9:
            self.mask_prob[:, :] = 0
            self.mask_prob[:,  name2idx['mul']] = 1
        elif self.progs.curr_step == 10:
            self.mask_prob[:, :] = 0
            self.mask_prob[:,  name2idx['rho']] = 1
        elif self.progs.curr_step == 11:
            self.mask_prob[:, :] = 0
            self.mask_prob[:,  name2idx['mul']] = 1
        elif self.progs.curr_step == 12:
            self.mask_prob[:, :] = 0
            self.mask_prob[:, name2idx['VPD']] = 1
        elif self.progs.curr_step == 13:
            self.mask_prob[:, :] = 0
            self.mask_prob[:, name2idx['Ga']] = 1
        elif self.progs.curr_step == 14:
            self.mask_prob[:, :] = 0
            self.mask_prob[:, name2idx['add']] = 1
        elif self.progs.curr_step == 15:
            self.mask_prob[:, :] = 0
            self.mask_prob[:, name2idx['delta']] = 1
        elif self.progs.curr_step == 16:
            self.mask_prob[:, :] = 0
            self.mask_prob[:, name2idx['add']] = 1
        elif self.progs.curr_step == 17:
            self.mask_prob[:, :] = 0
            self.mask_prob[:, name2idx['Psy']] = 1
        elif self.progs.curr_step == 18:
            self.mask_prob[:, :] = 0
            self.mask_prob[:, name2idx['mul']] = 1
        elif self.progs.curr_step == 19:
            self.mask_prob[:, :] = 0
            self.mask_prob[:, name2idx['Psy']] = 1
        elif self.progs.curr_step == 20:
            self.mask_prob[:, :] = 0
            self.mask_prob[:, name2idx['mul']] = 1
        elif self.progs.curr_step == 21:
            self.mask_prob[:, :] = 0
            self.mask_prob[:, name2idx['Ga']] = 1
        elif self.progs.curr_step == 22:
            self.mask_prob[:, :] = 0
            self.mask_prob[:, name2idx['div']] = 1
        elif self.progs.curr_step == 23:
            self.mask_prob[:, :] = 0
            self.mask_prob[:, name2idx['rsmin']] = 1
        elif self.progs.curr_step == 24:
            self.mask_prob[:, :] = 0
            self.mask_prob[:, name2idx['mul']] = 1
        elif self.progs.curr_step == 25:
            self.mask_prob[:, :] = 0
            self.mask_prob[:, name2idx['LAI']] = 1
        elif self.progs.curr_step == 26:
            self.mask_prob[:, :] = 0
            self.mask_prob[:, name2idx['mul']] = 1
        elif self.progs.curr_step == 27:
            self.mask_prob[:, :] = 0
            self.mask_prob[:, name2idx['mul']] = 1
        else:
            count_of_second = np.sum(self.progs.tokens.depth[:, :self.progs.curr_step + 1] == 9, axis=1)
            count_of_first = np.sum(self.progs.tokens.depth[:, :self.progs.curr_step + 1] == 8, axis=1)
            # self.GS_mask[:4]=0

            #27左子节点为F1，右子节点为F2，26左子节点为27，26右子节点为mul，26的右子节点mul的左子节点为F3，26的右子节点mul的右子节点为F4，
            # self.mask_prob[:, :] = self.GS_mask
            self.mask_prob[np.where((count_of_first == 1) & (count_of_second == 1)), :] = self.F1_mask
            self.mask_prob[np.where((count_of_first == 1) & (count_of_second == 2)), :] = self.F2_mask
            self.mask_prob[np.where((count_of_first == 2) & (count_of_second == 2)), :] = self.F12_mask
            self.mask_prob[np.where((count_of_first == 2) & (count_of_second == 3)), :] = self.F3_mask
            self.mask_prob[np.where((count_of_first == 2) & (count_of_second == 4)), :] = self.F4_mask
            if np.sum(self.mask_depth_B) > 0:
                self.mask_prob[self.mask_depth_B, :] = np.multiply(self.mask_prob[self.mask_depth_B, :],
                                                                   self.not_op_mask)

        return self.mask_prob

    def __repr__(self):
        return "SurfaceResistancePrior"
#