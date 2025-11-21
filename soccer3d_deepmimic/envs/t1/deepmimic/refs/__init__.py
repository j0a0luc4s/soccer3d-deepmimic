import os

import numpy as np
import json

ROOT_PATH = os.path.dirname(__file__)

T1_MJP_JOYSTICK_PATH = os.path.join(ROOT_PATH, "t1_mjp_joystick.json")


def load_ref(ref_name: str):
    ref_path = {
        "t1_mjp_joystick": T1_MJP_JOYSTICK_PATH
    }[ref_name]

    ref = {}

    with open(ref_path) as ref_file:
        ref_raw = json.load(ref_file)

        ref["qposs"] = np.array(ref_raw["qposs"])
        ref["qvels"] = np.array(ref_raw["qvels"])
        ref["xiposs"] = np.array(ref_raw["xiposs"])
        ref["xmats"] = np.array(ref_raw["xmats"])
        ref["cvels"] = np.array(ref_raw["cvels"])
        ref["subtree_coms"] = np.array(ref_raw["subtree_coms"])

    return ref
