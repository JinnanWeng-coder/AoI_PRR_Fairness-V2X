import time
import random
import numpy as np
import torch
import os
import scipy.io
import Classes.Environment_Platoon as ENV
from local_critic import Agent
from global_critic import Global_Critic
from Classes.buffer import ReplayBuffer

# ---- Fix random seed for reproducibility ----
SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
torch.cuda.manual_seed_all(SEED)
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False
# ----------------------------------------------

'''
---------------------------------------------------------------------------------------
Simulation code of the paper:
    "AoI-Aware Resource Allocation for Platoon-Based C-V2X Networks via Multi-Agent 
                        Multi-Task Reinforcement Learning"

Written by  : Mohammad Parvini, M.Sc. student at Tarbiat Modares University.
---------------------------------------------------------------------------------------
---> We have built our simulation following the urban case defined in Annex A of 
     3GPP, TS 36.885, "Study on LTE-based V2X Services".
---------------------------------------------------------------------------------------
'''

start = time.time()
# ################## SETTINGS ######################
up_lanes = [i / 2.0 for i in
            [3.5 / 2, 3.5 / 2 + 3.5, 250 + 3.5 / 2, 250 + 3.5 + 3.5 / 2, 500 + 3.5 / 2, 500 + 3.5 + 3.5 / 2]]
down_lanes = [i / 2.0 for i in
              [250 - 3.5 - 3.5 / 2, 250 - 3.5 / 2, 500 - 3.5 - 3.5 / 2, 500 - 3.5 / 2, 750 - 3.5 - 3.5 / 2,
               750 - 3.5 / 2]]
left_lanes = [i / 2.0 for i in
              [3.5 / 2, 3.5 / 2 + 3.5, 433 + 3.5 / 2, 433 + 3.5 + 3.5 / 2, 866 + 3.5 / 2, 866 + 3.5 + 3.5 / 2]]
right_lanes = [i / 2.0 for i in
               [433 - 3.5 - 3.5 / 2, 433 - 3.5 / 2, 866 - 3.5 - 3.5 / 2, 866 - 3.5 / 2, 1299 - 3.5 - 3.5 / 2,
                1299 - 3.5 / 2]]
print('------------- lanes are -------------')
print('up_lanes :', up_lanes)
print('down_lanes :', down_lanes)
print('left_lanes :', left_lanes)
print('right_lanes :', right_lanes)
print('------------------------------------')
width = 750 / 2
height = 1298 / 2
IS_TRAIN = 1
IS_TEST = 1 - IS_TRAIN
label = 'marl_model'
# ------------------------------------------------------------------------------------------------------------------ #
# simulation parameters:
# ------------------------------------------------------------------------------------------------------------------ #
# ------------------------------------------------------------------------------------------------------------------ #
size_platoon = 4
n_veh = 20  # n_platoon * size_platoon
n_platoon = int(n_veh / size_platoon)  # number of platoons
n_RB = 3  # number of resource blocks
n_S = 2  # decision parameter for Intra/Inter platoon communication
Gap = 25 # meter
max_power = 30  # platoon leader maximum power in dbm ---> watt = 10^[(dbm - 30)/10]
V2I_min = 540   # minimum required data rate for V2I Communication = 3bps/Hz --> 3 * B.W * time_fast = 540
bandwidth = int(180000)
V2V_size = int((4000) * 8) # CAM message size
# ------------------------------------------------------------------------------------------------------------------ #
# ------------------------------------------------------------------------------------------------------------------ #
## Initializations ##
# device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
# ------- characteristics related to the network -------- #
batch_size = 64
memory_size = 50000
gamma = 0.99
alpha = 0.0001
beta = 0.001
update_actor_interval = 2 # d in the paper, delay the policy update by d
noise = 0.3  # constant exploration noise (original mode, no decay)
# actor and critic hidden layers
C_fc1_dims = 1024
C_fc2_dims = 512
C_fc3_dims = 256

l_c1_dims = 512
l_c2_dims = 256

A_fc1_dims = 1024
A_fc2_dims = 512
# ------------------------------

tau = 0.005
env = ENV.Environ(down_lanes, up_lanes, left_lanes, right_lanes, width, height, n_veh, size_platoon, n_RB,
                  V2I_min, bandwidth, V2V_size, Gap)
env.new_random_game()  # initialize parameters in env

n_episode = 1000
n_step_per_episode = int(env.time_slow / env.time_fast)
n_episode_test = 100  # test episodes
# ------------------------------------------------------------------------------------------------------------------ #
def get_state(env, idx):
    """ Get state from the environment """

    V2I_abs = (env.V2I_channels_abs[idx * size_platoon] - 60) / 60.0

    V2V_abs = (env.V2V_channels_abs[idx * size_platoon, idx * size_platoon + (1 + np.arange(size_platoon - 1))] - 60)/60.0

    V2I_fast = (env.V2I_channels_with_fastfading[idx * size_platoon, :] - env.V2I_channels_abs[
        idx * size_platoon] + 10) / 35

    V2V_fast = (env.V2V_channels_with_fastfading[idx * size_platoon, idx * size_platoon + (1 + np.arange(size_platoon - 1)), :]
                - env.V2V_channels_abs[idx * size_platoon, idx * size_platoon +
                                       (1 + np.arange(size_platoon - 1))].reshape(size_platoon - 1, 1) + 10) / 35

    Interference = (env.Interference_all[idx] + 60) / 60

    AoI_levels = env.AoI[idx] / (int(env.time_slow / env.time_fast))

    # ------ PRR replaces V2V_load_remaining (PRR = 1 - demand_ratio, same info) ------
    prr_state = np.asarray([env.compute_prr()[idx]])              # this agent's PRR [0,1]
    fairness_state = np.asarray([env.jains_fairness(env.AoI)])    # system-level Jain's fairness [1/P,1]

    return np.concatenate((np.reshape(V2I_abs, -1), np.reshape(V2I_fast, -1), np.reshape(V2V_abs, -1),
                           np.reshape(V2V_fast, -1), np.reshape(Interference, -1), np.reshape(AoI_levels, -1),
                           prr_state, fairness_state), axis=0)
# ------------------------------------------------------------------------------------------------------------------ #
# ------------------------------------------------------------------------------------------------------------------ #
n_input = len(get_state(env=env, idx=0))
n_output = 3  # number of actions ---> channel selection, mode selection, power
# --------------------------------------------------------------
agents = []
for index_agent in range(n_platoon):
    print("Initializing agent", index_agent+1)
    agent = Agent(alpha, beta, n_input, tau, n_output, gamma, l_c1_dims, l_c2_dims,
                  A_fc1_dims, A_fc2_dims, batch_size, n_platoon, index_agent, noise)
    agents.append(agent)
memory = ReplayBuffer(memory_size, n_input, n_output, n_platoon)
print("Initializing Global critic ...")
global_agent = Global_Critic(beta, n_input, tau, n_output, gamma, C_fc1_dims, C_fc2_dims, C_fc3_dims,
                 batch_size, n_platoon, update_actor_interval, noise)
# ------------------------------------------------------------------------------------------------------------------ #
# ------------------------------------------------------------------------------------------------------------------ #
AoI_evolution = np.zeros([n_platoon, n_episode_test, n_step_per_episode], dtype=np.float16)
Demand_total = np.zeros([n_platoon, n_episode_test, n_step_per_episode], dtype=np.float16)
V2I_total = np.zeros([n_platoon, n_episode_test, n_step_per_episode], dtype=np.float16)
V2V_total = np.zeros([n_platoon, n_episode_test, n_step_per_episode], dtype=np.float16)
power_total = np.zeros([n_platoon, n_episode_test, n_step_per_episode], dtype=np.float16)

AoI_total = np.zeros([n_platoon, n_episode], dtype=np.float16)
record_reward_t1_ = np.zeros([n_platoon, n_episode], dtype=np.float16)
record_reward_t2_ = np.zeros([n_platoon, n_episode], dtype=np.float16)
record_reward_global_ = np.zeros([n_episode], dtype=np.float16)
# ------ NEW: PRR and Jain's fairness recording ------
PRR_total = np.zeros([n_platoon, n_episode_test, n_step_per_episode], dtype=np.float16)
PRR_episode = np.zeros([n_platoon, n_episode], dtype=np.float16)
Fairness_total = np.zeros([n_episode_test, n_step_per_episode], dtype=np.float16)
Fairness_episode = np.zeros([n_episode], dtype=np.float16)
# ------ NEW: best-checkpoint tracking ------
#   Rolling window of last W episodes; evaluate constraint+score on the window.
#   Gate (QoS hard constraints):  mean PRR >= PRR_min   AND   AoI 90th percentile <= AoI_max
#   Score (primary criterion):    mean Jain's fairness on window (higher = better)
#   Warmup: skip first `best_warmup` episodes so best is not dominated by early noise.
best_window = 20
best_warmup = 100
best_PRR_min = 0.90
best_AoI_max = 10.0
best_score = -np.inf
best_episode = -1
best_history = np.zeros(n_episode, dtype=np.float32)  # score per episode (-inf coded as nan)
# ------------------------------------------------------------------------------------------------------------------ #
if IS_TRAIN:
    '''
    The following three lines can be used to load the saved models
    '''
    # global_agent.load_models()
    # for i in range(n_platoon):
    #     agents[i].load_models()
    for i_episode in range(n_episode):
        done = False
        print("-------------------------------------------------------------------------------------------------------")

        record_reward_t1 = np.zeros([n_platoon, n_step_per_episode], dtype=np.float16)
        record_reward_t2 = np.zeros([n_platoon, n_step_per_episode], dtype=np.float16)
        record_AoI = np.zeros([n_platoon, n_step_per_episode], dtype=np.float16)

        env.V2V_demand = env.V2V_demand_size * np.ones(n_platoon, dtype=np.float16)
        env.individual_time_limit = env.time_slow * np.ones(n_platoon, dtype=np.float16)
        env.active_links = np.ones((int(env.n_Veh / env.size_platoon)), dtype='bool')
        if i_episode == 0:
            env.AoI = np.ones(int(n_platoon)) * 100

        # ------ Position refresh cadence ------
        # Change RENEW_POS_EVERY to tune how often vehicle positions are updated.
        #   = 1  -> every episode (previous setting)
        #   = 5  -> every 5 episodes (current)
        #   = 10 -> every 10 episodes (next experiment)
        RENEW_POS_EVERY = 5
        if i_episode % RENEW_POS_EVERY == 0:
            env.renew_positions()                   # update vehicle positions (small delta)
            env.renew_channel(n_veh, size_platoon)  # update channel slow fading
            env.renew_channels_fastfading()         # update channel fast fading

        state_old_all = []
        for i in range(n_platoon):
            state = get_state(env=env, idx=i)
            state_old_all.append(state)

        for i_step in range(n_step_per_episode):
            state_new_all = []
            action_all = []
            action_all_training = np.zeros([n_platoon, n_output], dtype=np.int)
            # receive observation
            for i in range(n_platoon):
                action = agents[i].choose_action(state_old_all[i])
                action = np.clip(action, -0.999, 0.999)
                action_all.append(action)

                action_all_training[i, 0] = ((action[0]+1)/2) * n_RB  # chosen RB
                action_all_training[i, 1] = ((action[1]+1)/2) * n_S  # Inter/Intra platoon mode
                action_all_training[i, 2] = np.round(np.clip(((action[2]+1)/2) * max_power, 1, max_power))  # power selected by PL

            # All the agents take actions simultaneously, obtain reward, and update the environment
            action_temp = action_all_training.copy()
            task_1_r, task_2_r, global_reward, platoon_AoI, C_rate, V_rate, Demand_R, V2V_success, \
                step_prr, step_fairness = env.act_for_training(action_temp)
            for i in range(n_platoon):
                record_reward_t1[i, i_step] = task_1_r[i]
                record_reward_t2[i, i_step] = task_2_r[i]
                record_AoI[i, i_step] = env.AoI[i]

            env.renew_channels_fastfading()
            env.Compute_Interference(action_temp)
            # get new state
            for i in range(n_platoon):
                state_new = get_state(env, i)
                state_new_all.append(state_new)

            if i_step == n_step_per_episode - 1:
                done = True

            # taking the agents actions, states and reward
            memory.store_transition(np.asarray(state_old_all).flatten(), np.asarray(action_all).flatten(),
                                    global_reward, task_1_r, task_2_r, np.asarray(state_new_all).flatten(), done)

            # agents take random samples and learn
            if memory.mem_cntr >= batch_size:
                states, actions, rewards_g, rewards_t1, rewards_t2, states_, dones = memory.sample_buffer(batch_size)

                global_agent.global_learn(agents, states, actions, rewards_g, rewards_t1, rewards_t2, states_, dones)

            # old observation = new_observation
            for i in range(n_platoon):
                state_old_all[i] = state_new_all[i]
            print("-----------------------------------")
            print('Episode:', i_episode)
            print('iteration:', i_step)
            print('agents task 1 rewards :\n', task_1_r)
            print('agents task 2 rewards :\n', task_2_r)
            print('agents global rewards :\n', global_reward)
            print('agents PRR :\n', step_prr)
            print('AoI Jain fairness :', step_fairness)

            for i in range(n_platoon):
                AoI_evolution[i, i_episode % 100, i_step] = platoon_AoI[i]
                Demand_total[i, i_episode % 100, i_step] = Demand_R[i]
                V2I_total[i, i_episode % 100, i_step] = C_rate[i]
                V2V_total[i, i_episode % 100, i_step] = V_rate[i]
                power_total[i, i_episode % 100, i_step] = action_temp[i, 2]
                PRR_total[i, i_episode % 100, i_step] = step_prr[i]
            Fairness_total[i_episode % 100, i_step] = step_fairness

        record_reward_t1_[:, i_episode] = np.mean(record_reward_t1, axis=1)
        record_reward_t2_[:, i_episode] = np.mean(record_reward_t2, axis=1)
        record_reward_global_[i_episode] = global_reward
        AoI_total[:, i_episode] = np.mean(record_AoI, axis=1)
        PRR_episode[:, i_episode] = step_prr  # PRR at end of frame (final delivery status)
        Fairness_episode[i_episode] = step_fairness

        if i_episode % 50 == 0:
            global_agent.save_models()
            for i in range(n_platoon):
                agents[i].save_models()

        # ---------------- Best-checkpoint tracking (episode-level Jain's) ----------------
        # Metric口径 matches the final boxplot figure: use per-episode mean AoI
        # (AoI_total[:, ep] = mean over time-slots within episode) as the per-platoon
        # sample, compute Jain's over each episode in the window, then average.
        # This replaces the old Fairness_episode-based score which used the noisy
        # time-slot snapshot with a structurally lower ceiling (~0.75).
        if i_episode >= best_warmup and i_episode >= best_window - 1:
            lo = i_episode - best_window + 1
            # Gate 1: PRR — window mean of per-platoon end-of-episode PRR
            window_PRR = float(np.mean(PRR_episode[:, lo:i_episode + 1]))
            # Gate 2: AoI 90th percentile over the window (same as CDF plot)
            window_AoI_90 = float(np.percentile(AoI_total[:, lo:i_episode + 1], 90))
            # Score: episode-level Jain's averaged over the window
            window_AoI = np.asarray(AoI_total[:, lo:i_episode + 1], dtype=np.float64)  # (P, W)
            sum_x  = window_AoI.sum(axis=0)          # (W,)
            sum_x2 = (window_AoI ** 2).sum(axis=0)   # (W,)
            jain_per_ep = np.where(sum_x2 > 0, (sum_x ** 2) / (n_platoon * sum_x2 + 1e-12), 1.0)
            window_fair = float(jain_per_ep.mean())

            if window_PRR >= best_PRR_min and window_AoI_90 <= best_AoI_max:
                score = window_fair
                best_history[i_episode] = score
                if score > best_score:
                    best_score = score
                    best_episode = i_episode
                    print(f"*** NEW BEST @ep {i_episode}: fairness={score:.4f}, "
                          f"PRR={window_PRR:.4f}, AoI_90={window_AoI_90:.2f} ***")
                    global_agent.save_best()
                    for i in range(n_platoon):
                        agents[i].save_best()
            else:
                best_history[i_episode] = np.nan
        else:
            best_history[i_episode] = np.nan

    print('Training Done. Saving models...')
    current_dir = os.path.dirname(os.path.realpath(__file__))

    reward_path_t1 = os.path.join(current_dir, "model/" + label + '/reward_t1.mat')
    reward_path_t2 = os.path.join(current_dir, "model/" + label + '/reward_t2.mat')
    reward_path_global = os.path.join(current_dir, "model/" + label + '/reward_global.mat')
    AoI_path = os.path.join(current_dir, "model/" + label + '/AoI.mat')
    AoI_evolution_path = os.path.join(current_dir, "model/" + label + '/AoI_evolution.mat')
    Demand_path = os.path.join(current_dir, "model/" + label + '/demand.mat')
    V2I_path = os.path.join(current_dir, "model/" + label + '/V2I.mat')
    V2V_path = os.path.join(current_dir, "model/" + label + '/V2V.mat')
    power_path = os.path.join(current_dir, "model/" + label + '/power.mat')

    scipy.io.savemat(reward_path_t1, {'reward_t1': record_reward_t1_})
    scipy.io.savemat(reward_path_t2, {'reward_t2': record_reward_t2_})
    scipy.io.savemat(reward_path_global, {'reward_global': record_reward_global_})
    scipy.io.savemat(AoI_path, {'AoI': AoI_total})
    scipy.io.savemat(AoI_evolution_path, {'AoI_evolution': AoI_evolution})
    scipy.io.savemat(Demand_path, {'demand': Demand_total})
    scipy.io.savemat(V2I_path, {'V2I': V2I_total})
    scipy.io.savemat(V2V_path, {'V2V': V2V_total})
    scipy.io.savemat(power_path, {'power': power_total})
    # ------ NEW: save PRR and Jain's fairness ------
    PRR_path = os.path.join(current_dir, "model/" + label + '/PRR.mat')
    PRR_episode_path = os.path.join(current_dir, "model/" + label + '/PRR_episode.mat')
    Fairness_path = os.path.join(current_dir, "model/" + label + '/Fairness.mat')
    Fairness_episode_path = os.path.join(current_dir, "model/" + label + '/Fairness_episode.mat')
    scipy.io.savemat(PRR_path, {'PRR': PRR_total})
    scipy.io.savemat(PRR_episode_path, {'PRR_episode': PRR_episode})
    scipy.io.savemat(Fairness_path, {'Fairness': Fairness_total})
    scipy.io.savemat(Fairness_episode_path, {'Fairness_episode': Fairness_episode})
    # ------ Best-checkpoint tracking metadata ------
    best_info_path = os.path.join(current_dir, "model/" + label + '/best_info.mat')
    scipy.io.savemat(best_info_path, {
        'best_history': best_history,
        'best_score': float(best_score) if np.isfinite(best_score) else np.nan,
        'best_episode': best_episode,
        'best_window': best_window,
        'best_warmup': best_warmup,
        'best_PRR_min': best_PRR_min,
        'best_AoI_max': best_AoI_max,
    })
    print(f"Best checkpoint summary: ep={best_episode}, fairness={best_score:.4f}")

    global_agent.save_models()
    for i in range(n_platoon):
        agents[i].save_models()
# ------------------------------------------------------------------------------------------------------------------ #
# ----------------------------- EVALUATION (IS_TEST) : load best model & run greedy ------------------------------- #
# ------------------------------------------------------------------------------------------------------------------ #
if IS_TEST:
    print("============== Loading BEST checkpoint for evaluation ==============")
    global_agent.load_best()
    for i in range(n_platoon):
        agents[i].load_best()
        agents[i].noise = 0.0   # pure greedy policy at test time

    eval_AoI_total       = np.zeros([n_platoon, n_episode_test], dtype=np.float32)
    eval_PRR_episode     = np.zeros([n_platoon, n_episode_test], dtype=np.float32)
    eval_Fairness_episode = np.zeros([n_episode_test], dtype=np.float32)
    eval_AoI_evolution   = np.zeros([n_platoon, n_episode_test, n_step_per_episode], dtype=np.float16)
    eval_V2I_total       = np.zeros([n_platoon, n_episode_test, n_step_per_episode], dtype=np.float16)
    eval_V2V_total       = np.zeros([n_platoon, n_episode_test, n_step_per_episode], dtype=np.float16)
    eval_Demand_total    = np.zeros([n_platoon, n_episode_test, n_step_per_episode], dtype=np.float16)
    eval_PRR_total       = np.zeros([n_platoon, n_episode_test, n_step_per_episode], dtype=np.float16)
    eval_Fairness_total  = np.zeros([n_episode_test, n_step_per_episode], dtype=np.float16)

    for i_episode in range(n_episode_test):
        print("---------- TEST Episode {} / {} ----------".format(i_episode + 1, n_episode_test))
        env.V2V_demand = env.V2V_demand_size * np.ones(n_platoon, dtype=np.float16)
        env.individual_time_limit = env.time_slow * np.ones(n_platoon, dtype=np.float16)
        env.active_links = np.ones((int(env.n_Veh / env.size_platoon)), dtype='bool')
        if i_episode == 0:
            env.AoI = np.ones(int(n_platoon)) * 100

        if i_episode % 20 == 0:
            env.renew_positions()
            env.renew_channel(n_veh, size_platoon)
            env.renew_channels_fastfading()

        record_AoI_test = np.zeros([n_platoon, n_step_per_episode], dtype=np.float32)

        state_old_all = [get_state(env=env, idx=i) for i in range(n_platoon)]

        for i_step in range(n_step_per_episode):
            action_all_training = np.zeros([n_platoon, n_output], dtype=np.int)
            for i in range(n_platoon):
                action = agents[i].choose_action(state_old_all[i])
                action = np.clip(action, -0.999, 0.999)
                action_all_training[i, 0] = ((action[0] + 1) / 2) * n_RB
                action_all_training[i, 1] = ((action[1] + 1) / 2) * n_S
                action_all_training[i, 2] = np.round(np.clip(((action[2] + 1) / 2) * max_power, 1, max_power))

            action_temp = action_all_training.copy()
            platoon_AoI, C_rate, V_rate, Demand_R, _elements, V2V_success, step_prr, step_fairness = \
                env.act_for_testing(action_temp)

            for i in range(n_platoon):
                record_AoI_test[i, i_step] = env.AoI[i]
                eval_AoI_evolution[i, i_episode, i_step] = platoon_AoI[i]
                eval_V2I_total[i, i_episode, i_step] = C_rate[i]
                eval_V2V_total[i, i_episode, i_step] = V_rate[i]
                eval_Demand_total[i, i_episode, i_step] = Demand_R[i]
                eval_PRR_total[i, i_episode, i_step] = step_prr[i]
            eval_Fairness_total[i_episode, i_step] = step_fairness

            env.renew_channels_fastfading()
            env.Compute_Interference(action_temp)
            for i in range(n_platoon):
                state_old_all[i] = get_state(env, i)

        eval_AoI_total[:, i_episode] = np.mean(record_AoI_test, axis=1)
        eval_PRR_episode[:, i_episode] = step_prr
        eval_Fairness_episode[i_episode] = step_fairness

    # ---------------- Save eval results ----------------
    current_dir = os.path.dirname(os.path.realpath(__file__))
    eval_dir = os.path.join(current_dir, "model/" + label)
    if not os.path.isdir(eval_dir):
        os.makedirs(eval_dir)

    scipy.io.savemat(os.path.join(eval_dir, 'eval_AoI.mat'),             {'eval_AoI':             eval_AoI_total})
    scipy.io.savemat(os.path.join(eval_dir, 'eval_PRR_episode.mat'),     {'eval_PRR_episode':     eval_PRR_episode})
    scipy.io.savemat(os.path.join(eval_dir, 'eval_Fairness_episode.mat'),{'eval_Fairness_episode':eval_Fairness_episode})
    scipy.io.savemat(os.path.join(eval_dir, 'eval_AoI_evolution.mat'),   {'eval_AoI_evolution':   eval_AoI_evolution})
    scipy.io.savemat(os.path.join(eval_dir, 'eval_V2I.mat'),             {'eval_V2I':             eval_V2I_total})
    scipy.io.savemat(os.path.join(eval_dir, 'eval_V2V.mat'),             {'eval_V2V':             eval_V2V_total})
    scipy.io.savemat(os.path.join(eval_dir, 'eval_demand.mat'),          {'eval_demand':          eval_Demand_total})
    scipy.io.savemat(os.path.join(eval_dir, 'eval_PRR.mat'),             {'eval_PRR':             eval_PRR_total})
    scipy.io.savemat(os.path.join(eval_dir, 'eval_Fairness.mat'),        {'eval_Fairness':        eval_Fairness_total})

    # ---------------- Numerical summary (same口径 as boxplot) ----------------
    mean_aoi_per_p = np.mean(eval_AoI_total, axis=1)        # (P,)
    mean_prr_per_p = np.mean(eval_PRR_episode, axis=1)
    sum_x  = eval_AoI_total.sum(axis=0)
    sum_x2 = (eval_AoI_total.astype(np.float64) ** 2).sum(axis=0)
    jain_per_ep = np.where(sum_x2 > 0, (sum_x ** 2) / (n_platoon * sum_x2 + 1e-12), 1.0)
    eval_jain_mean = float(jain_per_ep.mean())
    eval_aoi_p90   = float(np.percentile(eval_AoI_total, 90))

    eval_summary = {
        'eval_mean_AoI_per_platoon': mean_aoi_per_p.astype(np.float64),
        'eval_mean_PRR_per_platoon': mean_prr_per_p.astype(np.float64),
        'eval_mean_AoI':            float(np.mean(mean_aoi_per_p)),
        'eval_mean_PRR':            float(np.mean(mean_prr_per_p)),
        'eval_AoI_p90':             eval_aoi_p90,
        'eval_jain_episode_level':  eval_jain_mean,
        'eval_n_episode':           n_episode_test,
    }
    scipy.io.savemat(os.path.join(eval_dir, 'eval_summary.mat'), eval_summary)

    print("\n========== EVAL SUMMARY (best checkpoint, n={} eps) ==========".format(n_episode_test))
    print("Per-platoon mean AoI :", np.round(mean_aoi_per_p, 3))
    print("Per-platoon mean PRR :", np.round(mean_prr_per_p, 4))
    print("System mean AoI      : {:.3f}".format(np.mean(mean_aoi_per_p)))
    print("System mean PRR      : {:.4f}".format(np.mean(mean_prr_per_p)))
    print("AoI 90th percentile  : {:.3f}".format(eval_aoi_p90))
    print("Jain (episode-level) : {:.4f}".format(eval_jain_mean))
    print("================================================================\n")
    
end = time.time()
print("simulation took this much time ... ", end - start)