%% Algorithm 1 (Modified MADDPG with TDec) + AoI Fairness 结果可视化
clear; clc; close all;

% 设置绘图风格
set(0, 'DefaultLineLineWidth', 1.5);
set(0, 'DefaultAxesFontSize', 12);
set(0, 'DefaultAxesFontWeight', 'bold');
set(0, 'DefaultFigureColor', [1 1 1]);
colors = lines(7);  % 统一配色

%% 1. 任务分解奖励对比 (Task-specific Rewards)
if exist('reward_t1.mat', 'file') && exist('reward_t2.mat', 'file')
    load('reward_t1.mat');
    load('reward_t2.mat');

    avg_t1 = mean(reward_t1, 1);
    avg_t2 = mean(reward_t2, 1);

    figure('Name', 'Task Decomposition Rewards');
    plot(movmean(avg_t1, 10), 'b', 'LineWidth', 1.5, 'DisplayName', 'Task 1: V2V/CAM');
    hold on;
    plot(movmean(avg_t2, 10), 'r', 'LineWidth', 1.5, 'DisplayName', 'Task 2: V2I/AoI');
    grid on;
    xlabel('Episode');
    ylabel('Local Reward');
    title('Convergence of Decomposed Tasks');
    legend('Location', 'southoutside', 'Orientation', 'horizontal');
    hold off;
    saveas(gcf, 'Algo1_Result_1_Task_Rewards.png');
end

%% 2. 全局奖励曲线 (Global Reward = Interference + Jain Fairness)
if exist('reward_global.mat', 'file')
    load('reward_global.mat');
    if size(reward_global, 1) > 1
        avg_global = mean(reward_global, 1);
    else
        avg_global = reward_global;
    end

    figure('Name', 'Global Reward');
    plot(movmean(avg_global, 20), 'Color', [0.4660 0.6740 0.1880], 'LineWidth', 2);
    grid on;
    title('Global Reward (Interference + AoI Fairness)');
    xlabel('Episode');
    ylabel('Global Reward');
    saveas(gcf, 'Algo1_Result_2_Global_Reward.png');
end

%% 3. AoI CDF
if exist('AoI.mat', 'file')
    load('AoI.mat');

    if size(AoI, 2) >= 100
        stable_aoi_data = AoI(:, end-99:end);
    else
        stable_aoi_data = AoI;
    end
    aoi_vector = stable_aoi_data(:);
    [f, x] = ecdf(aoi_vector);

    figure('Name', 'AoI CDF');
    plot(x, f, 'LineWidth', 2, 'Color', [0 0.4470 0.7410]);
    grid on;
    xlabel('Age of Information (AoI)');
    ylabel('Probability (P \leq x)');
    title('CDF of Average AoI (Last 100 Episodes)');
    xlim([0 max(x)*1.1]);
    ylim([0 1.05]);
    p90 = prctile(aoi_vector, 90);
    line([p90 p90], [0 0.9], 'Color', 'r', 'LineStyle', '--');
    text(p90, 0.4, ['  90th Pctl: ', num2str(round(p90,2))], 'Color', 'r');
    saveas(gcf, 'Algo1_Result_3_AoI_CDF.png');
end

%% 4. AoI 实时锯齿演进 (每个 platoon 单独画)
if exist('AoI_evolution.mat', 'file')
    load('AoI_evolution.mat');
    % AoI_evolution: [n_platoon, 100, n_step]
    n_platoon = size(AoI_evolution, 1);

    figure('Name', 'AoI Per-Platoon Evolution');
    hold on;
    for p = 1:n_platoon
        aoi_p = squeeze(AoI_evolution(p, end, :));
        plot(aoi_p, 'LineWidth', 1.2, 'DisplayName', ['Platoon ', num2str(p)]);
    end
    grid on;
    title('Intra-Episode AoI: Per-Platoon Sawtooth');
    xlabel('Step (1 ms each)');
    ylabel('Instantaneous AoI');
    legend('Location', 'southoutside', 'Orientation', 'horizontal');
    hold off;
    saveas(gcf, 'Algo1_Result_4_AoI_Evolution.png');
end

%% 5. V2V 需求消耗
if exist('demand.mat', 'file')
    load('demand.mat');
    last_demand = squeeze(mean(demand(:, end, :), 1));

    figure('Name', 'V2V Demand Depletion');
    plot(last_demand, 'm', 'LineWidth', 2);
    grid on;
    title('Intra-Episode: V2V Demand Depletion');
    xlabel('Step');
    ylabel('Remaining Demand (bits)');
    saveas(gcf, 'Algo1_Result_5_Demand_Step.png');
end

%% 6. V2I / V2V 速率对比
if exist('V2I.mat', 'file') && exist('V2V.mat', 'file')
    load('V2I.mat');
    load('V2V.mat');
    mean_v2i = squeeze(mean(mean(V2I, 1), 2));
    mean_v2v = squeeze(mean(mean(V2V, 1), 2));

    figure('Name', 'Rate Comparison');
    plot(mean_v2i, 'r', 'DisplayName', 'V2I Rate');
    hold on;
    plot(mean_v2v, 'k', 'DisplayName', 'V2V Rate');
    grid on;
    legend('Location', 'southoutside', 'Orientation', 'horizontal');
    title('Transmission Rate Comparison');
    xlabel('Step');
    ylabel('Rate (bps)');
    saveas(gcf, 'Algo1_Result_6_Rate_Comparison.png');
end

%% ====================================================================
%%  NEW METRICS: PRR & Jain's Fairness
%% ====================================================================

%% 7. Jain's Fairness 收敛曲线 (per episode)
if exist('Fairness_episode.mat', 'file')
    load('Fairness_episode.mat');  % Fairness_episode: [1, n_episode] or [n_episode]
    fair_vec = Fairness_episode(:)';

    figure('Name', 'Jain Fairness Convergence');
    plot(fair_vec, 'Color', [0.7 0.7 0.7], 'LineWidth', 0.5); hold on;
    plot(movmean(fair_vec, 20), 'Color', [0.8500 0.3250 0.0980], 'LineWidth', 2.5);
    grid on;
    xlabel('Episode');
    ylabel("Jain's Fairness Index");
    title("AoI Fairness Convergence (Jain's Index)");
    ylim([0 1.05]);
    yline(1.0, 'g--', 'Perfect Fairness', 'LineWidth', 1.2, 'LabelHorizontalAlignment', 'left');
    legend('Raw', 'Smoothed (window=20)', 'Location', 'southeast');
    hold off;
    saveas(gcf, 'Algo1_Result_7_Fairness_Convergence.png');
end

%% 8. Jain's Fairness 时隙内演进 (intra-episode)
if exist('Fairness.mat', 'file')
    load('Fairness.mat');  % Fairness: [100, n_step]
    last_fair = Fairness(end, :);
    avg_fair = mean(Fairness, 1);

    figure('Name', 'Intra-Episode Fairness');
    plot(avg_fair, 'Color', [0.8500 0.3250 0.0980], 'LineWidth', 2);
    hold on;
    plot(last_fair, 'Color', [0.8500 0.3250 0.0980 0.3], 'LineWidth', 0.8);
    grid on;
    xlabel('Step (1 ms each)');
    ylabel("Jain's Fairness Index");
    title('Intra-Episode: AoI Fairness Evolution');
    ylim([0 1.05]);
    legend('Mean over episodes', 'Last episode', 'Location', 'southeast');
    hold off;
    saveas(gcf, 'Algo1_Result_8_Fairness_IntraEpisode.png');
end

%% 9. PRR 收敛曲线 (per episode, per platoon)
if exist('PRR_episode.mat', 'file')
    load('PRR_episode.mat');  % PRR_episode: [n_platoon, n_episode]
    n_platoon = size(PRR_episode, 1);

    figure('Name', 'PRR Convergence');
    hold on;
    for p = 1:n_platoon
        plot(movmean(PRR_episode(p, :), 20), 'LineWidth', 1.5, ...
             'DisplayName', ['Platoon ', num2str(p)]);
    end
    avg_prr = mean(PRR_episode, 1);
    plot(movmean(avg_prr, 20), 'k--', 'LineWidth', 2.5, 'DisplayName', 'System Avg');
    yline(0.9, 'r:', 'PRR_{min}=0.9', 'LineWidth', 1.5, ...
          'LabelHorizontalAlignment', 'left');
    grid on;
    xlabel('Episode');
    ylabel('Packet Reception Ratio');
    title('PRR Convergence per Platoon');
    ylim([0 1.05]);
    legend('Location', 'southoutside', 'Orientation', 'horizontal');
    hold off;
    saveas(gcf, 'Algo1_Result_9_PRR_Convergence.png');
end

%% 10. PRR CDF (收敛后分布)
if exist('PRR_episode.mat', 'file')
    load('PRR_episode.mat');

    if size(PRR_episode, 2) >= 100
        stable_prr = PRR_episode(:, end-99:end);
    else
        stable_prr = PRR_episode;
    end
    prr_vector = stable_prr(:);
    [fp, xp] = ecdf(prr_vector);

    figure('Name', 'PRR CDF');
    plot(xp, fp, 'LineWidth', 2, 'Color', [0.4940 0.1840 0.5560]);
    grid on;
    xlabel('Packet Reception Ratio');
    ylabel('Probability (P \leq x)');
    title('CDF of PRR (Last 100 Episodes)');
    xlim([0 1.05]);
    ylim([0 1.05]);
    xline(0.9, 'r--', 'PRR_{min}', 'LineWidth', 1.5);
    % 计算 PRR >= 0.9 的比例
    ratio_above = sum(prr_vector >= 0.9) / numel(prr_vector) * 100;
    text(0.5, 0.3, sprintf('PRR \\geq 0.9: %.1f%%', ratio_above), ...
         'FontSize', 14, 'FontWeight', 'bold', 'Color', 'r');
    saveas(gcf, 'Algo1_Result_10_PRR_CDF.png');
end

%% 11. 综合三指标仪表盘 (AoI vs PRR vs Fairness)
if exist('AoI.mat', 'file') && exist('PRR_episode.mat', 'file') && exist('Fairness_episode.mat', 'file')
    load('AoI.mat');
    load('PRR_episode.mat');
    load('Fairness_episode.mat');

    avg_aoi_ep = mean(AoI, 1);          % 各 episode 的平均 AoI
    avg_prr_ep = mean(PRR_episode, 1);   % 各 episode 的平均 PRR
    fair_ep = Fairness_episode(:)';
    episodes = 1:length(avg_aoi_ep);

    figure('Name', 'Three-Metric Dashboard', 'Position', [100 100 900 700]);

    % --- 子图 1: AoI ---
    subplot(3, 1, 1);
    plot(movmean(avg_aoi_ep, 20), 'Color', [0 0.4470 0.7410], 'LineWidth', 2);
    grid on; ylabel('Avg AoI');
    title('Three-Metric Training Dashboard');

    % --- 子图 2: PRR ---
    subplot(3, 1, 2);
    plot(movmean(avg_prr_ep, 20), 'Color', [0.4940 0.1840 0.5560], 'LineWidth', 2);
    hold on;
    yline(0.9, 'r--', 'LineWidth', 1);
    grid on; ylabel('Avg PRR');
    ylim([0 1.05]);

    % --- 子图 3: Fairness ---
    subplot(3, 1, 3);
    plot(movmean(fair_ep, 20), 'Color', [0.8500 0.3250 0.0980], 'LineWidth', 2);
    hold on;
    yline(1.0, 'g--', 'LineWidth', 1);
    grid on; ylabel("Jain's Fairness");
    xlabel('Episode');
    ylim([0 1.05]);

    saveas(gcf, 'Algo1_Result_11_Dashboard.png');
end

%% 12. AoI 公平性对比: 各 platoon 的 AoI 箱线图 (收敛后)
if exist('AoI.mat', 'file')
    load('AoI.mat');
    n_platoon = size(AoI, 1);

    if size(AoI, 2) >= 100
        stable_aoi = AoI(:, end-99:end)';  % [100, n_platoon]
    else
        stable_aoi = AoI';
    end

    figure('Name', 'AoI Boxplot per Platoon');
    boxplot(stable_aoi, 'Labels', arrayfun(@(x) ['P' num2str(x)], 1:n_platoon, 'UniformOutput', false));
    grid on;
    ylabel('Average AoI');
    title('AoI Distribution per Platoon (Last 100 Eps) - Fairness View');
    % 计算并标注 Jain's fairness
    mean_aoi_per_platoon = mean(stable_aoi, 1);
    jf = sum(mean_aoi_per_platoon)^2 / (n_platoon * sum(mean_aoi_per_platoon.^2));
    text(0.5, max(stable_aoi(:))*0.9, sprintf("Jain's Fairness = %.4f", jf), ...
         'FontSize', 13, 'FontWeight', 'bold', 'Color', [0.8500 0.3250 0.0980]);
    saveas(gcf, 'Algo1_Result_12_AoI_Boxplot.png');
end

%% 打印数值摘要
fprintf('\n========== Numerical Summary ==========\n');
if exist('AoI.mat', 'file')
    load('AoI.mat');
    last_aoi = AoI(:, end);
    fprintf('Final AoI per platoon: %s\n', mat2str(round(last_aoi', 2)));
    fprintf('Mean AoI (last ep):    %.2f\n', mean(last_aoi));
end
if exist('PRR_episode.mat', 'file')
    load('PRR_episode.mat');
    last_prr = PRR_episode(:, end);
    fprintf('Final PRR per platoon: %s\n', mat2str(round(last_prr', 3)));
    fprintf('Mean PRR (last ep):    %.3f\n', mean(last_prr));
end
if exist('Fairness_episode.mat', 'file')
    load('Fairness_episode.mat');
    fprintf('Final Jain Fairness:   %.4f\n', Fairness_episode(end));
end
fprintf('========================================\n');

%% ====================================================================
%%  SECTION 13: EVAL RESULTS (best-checkpoint greedy evaluation)
%% ====================================================================
if exist('eval_AoI.mat', 'file') && exist('eval_PRR_episode.mat', 'file') && exist('eval_Fairness_episode.mat', 'file')
    load('eval_AoI.mat');             % eval_AoI: [n_platoon, n_eval]
    load('eval_PRR_episode.mat');     % eval_PRR_episode: [n_platoon, n_eval]
    load('eval_Fairness_episode.mat');% eval_Fairness_episode: [1, n_eval]

    n_platoon_e = size(eval_AoI, 1);
    n_eval      = size(eval_AoI, 2);

    % --- 13a: Per-platoon AoI boxplot (eval) ---
    figure('Name', 'EVAL: AoI Boxplot per Platoon');
    boxplot(eval_AoI', 'Labels', arrayfun(@(x) ['P' num2str(x)], 1:n_platoon_e, 'UniformOutput', false));
    grid on; ylabel('Average AoI');
    title(sprintf('EVAL AoI Distribution per Platoon (n=%d eps, greedy)', n_eval));
    mean_aoi_p = mean(eval_AoI, 2);
    jf_eval = sum(mean_aoi_p)^2 / (n_platoon_e * sum(mean_aoi_p.^2));
    text(0.5, max(eval_AoI(:))*0.9, sprintf("Jain's Fairness = %.4f", jf_eval), ...
         'FontSize', 13, 'FontWeight', 'bold', 'Color', [0.8500 0.3250 0.0980]);
    saveas(gcf, 'Algo1_Result_13a_EVAL_AoI_Boxplot.png');

    % --- 13b: PRR boxplot (eval) ---
    figure('Name', 'EVAL: PRR Boxplot per Platoon');
    boxplot(eval_PRR_episode', 'Labels', arrayfun(@(x) ['P' num2str(x)], 1:n_platoon_e, 'UniformOutput', false));
    grid on; ylabel('Packet Reception Ratio');
    yline(0.9, 'r--', 'PRR_{min}=0.9', 'LineWidth', 1.5);
    ylim([0 1.05]);
    title(sprintf('EVAL PRR Distribution per Platoon (n=%d eps, greedy)', n_eval));
    saveas(gcf, 'Algo1_Result_13b_EVAL_PRR_Boxplot.png');

    % --- 13c: Train vs Eval comparison (last 100 train eps vs eval eps) ---
    if exist('AoI.mat', 'file')
        load('AoI.mat');
        if size(AoI, 2) >= 100
            train_aoi_last = AoI(:, end-99:end);
        else
            train_aoi_last = AoI;
        end
        train_mean_p = mean(train_aoi_last, 2);
        eval_mean_p  = mean(eval_AoI, 2);

        figure('Name', 'EVAL vs TRAIN: per-platoon mean AoI');
        bar([train_mean_p, eval_mean_p]);
        set(gca, 'XTickLabel', arrayfun(@(x) ['P' num2str(x)], 1:n_platoon_e, 'UniformOutput', false));
        legend({'Train (last 100 eps)', 'Eval (best ckpt, greedy)'}, 'Location', 'northoutside', 'Orientation', 'horizontal');
        grid on; ylabel('Mean AoI');
        title('Per-Platoon Mean AoI: Training Tail vs Best-Checkpoint Eval');
        saveas(gcf, 'Algo1_Result_13c_EVAL_vs_TRAIN.png');
    end

    % --- 13d: Numerical eval summary ---
    fprintf('\n========== EVAL Summary (best ckpt) ==========\n');
    fprintf('n_eval episodes      : %d\n', n_eval);
    fprintf('Mean AoI per platoon : %s\n', mat2str(round(mean_aoi_p', 2)));
    fprintf('Mean PRR per platoon : %s\n', mat2str(round(mean(eval_PRR_episode, 2)', 3)));
    fprintf('System mean AoI      : %.3f\n', mean(mean_aoi_p));
    fprintf('System mean PRR      : %.4f\n', mean(eval_PRR_episode(:)));
    fprintf('AoI 90th percentile  : %.3f\n', prctile(eval_AoI(:), 90));
    fprintf('Jain (episode-level) : %.4f\n', jf_eval);
    fprintf('==============================================\n');
end

if exist('best_info.mat', 'file')
    load('best_info.mat');
    fprintf('\n========== Best Checkpoint Info ==========\n');
    fprintf('best_episode : %d\n', best_episode);
    fprintf('best_score   : %.4f  (window-mean episode-level Jain)\n', best_score);
    fprintf('window=%d, warmup=%d, PRR_min=%.2f, AoI_max=%.1f\n', ...
        best_window, best_warmup, best_PRR_min, best_AoI_max);
    fprintf('==========================================\n');
end

fprintf('\nDone! 12 training figures + eval figures saved.\n');