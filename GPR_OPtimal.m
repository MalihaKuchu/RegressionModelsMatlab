   %% Optimal GPR Learning Points - Multi-Seed K-Fold Cross-Validation
    % Robust analysis using multiple seeds to find optimal training size
    % Uses K-fold CV for consistency
    
    clear; clc; close all;
    
    %% Input Data
    strut_thickness = [0.3, 0.35, 0.4, 0.45, 0.5, 0.3, 0.35, 0.4, 0.45, 0.5, ...
                       0.3, 0.35, 0.4, 0.45, 0.5, 0.3, 0.35, 0.4, 0.45, 0.5, ...
                       0.3, 0.35, 0.4, 0.45, 0.5]';
    
    strut_length = [0.7, 0.7, 0.7, 0.7, 0.7, 0.65, 0.65, 0.65, 0.65, 0.65, ...
                    0.6, 0.6, 0.6, 0.6, 0.6, 0.55, 0.55, 0.55, 0.55, 0.55, ...
                    0.5, 0.5, 0.5, 0.5, 0.5]';
    
    youngs_modulus = [15698.58713, 18440.4214, 20956.33793, 23524.59855, 27818.76678, ...
                      16776.32059, 19631.6086, 22820.62985, 25757.03279, 28647.58488, ...
                      17959.77011, 21904.7619, 24979.36487, 28384.54893, 30656.85647, ...
                      20461.17714, 23481.36804, 25611.33134, 30921.45949, 33940.32406, ...
                      22735.80989, 26732.37407, 29816.69216, 33733.24338, 37062.10319]';
    
    X = [strut_length, strut_thickness];
    y = youngs_modulus;
    n_total = length(y);
    
    %% Configuration
            seeds_to_test = [1, 25, 42, 89, 123, 359, 456, 685, 789, 1478, 2024, 2567, 3141, 4999, 5678, 8354, 9999, 11099, 12345, 13456];
    n_seeds = length(seeds_to_test);
    train_sizes = 5:1:24;  % Test from 5 to 24 training points
    kfolds = 5;            % 5-fold CV
    threshold_pct = 3;     % 3% RMSE improvement threshold
    
    fprintf('==============================================================\n');
    fprintf('MULTI-SEED GPR OPTIMAL TRAINING POINTS ANALYSIS\n');
    fprintf('==============================================================\n\n');
    fprintf('Dataset: %d total points\n', n_total);
    fprintf('Method: %d-fold Cross-Validation\n', kfolds);
    fprintf('Seeds tested: %d\n', n_seeds);
    fprintf('Convergence threshold: %.1f%% RMSE change\n\n', threshold_pct);
    fprintf('Starting analysis... This will take a few minutes.\n\n');
    
    %% Storage for all seeds
    all_results = cell(n_seeds, 1);  % Store results for each seed
    optimal_points_per_seed = zeros(n_seeds, 1);
    optimal_rmse_per_seed = zeros(n_seeds, 1);
    optimal_r2_per_seed = zeros(n_seeds, 1);
    
    %% Main Analysis Loop - Multi-Seed
    for seed_idx = 1:n_seeds
        current_seed = seeds_to_test(seed_idx);
        rng(current_seed);  % Set seed for reproducibility
        
        fprintf('[Seed %d/%d] Testing seed %d...\n', seed_idx, n_seeds, current_seed);
        
        % Storage for this seed
        results = zeros(length(train_sizes), 4); % [n_train, mean_rmse, std_rmse, mean_r2]
        
        for size_idx = 1:length(train_sizes)
            n_train = train_sizes(size_idx);
            n_test = n_total - n_train;
            
            if n_test < 2
                continue; % Need at least 2 test points
            end
            
            % Storage for K-fold results
            rmse_kfold = zeros(kfolds, 1);
            r2_kfold = zeros(kfolds, 1);
            
            % K-Fold Cross-Validation
            for fold = 1:kfolds
                % Randomly select train and test indices
                rand_idx = randperm(n_total);
                train_idx = rand_idx(1:n_train);
                test_idx = rand_idx(n_train+1:end);
                
                X_train = X(train_idx, :);
                y_train = y(train_idx);
                X_test = X(test_idx, :);
                y_test = y(test_idx);
                
                % Train GPR model
                try
                    mdl_gpr = fitrgp(X_train, y_train, 'Standardize', true, ...
                                    'KernelFunction', 'squaredexponential');
                    y_pred = predict(mdl_gpr, X_test);
                    
                    rmse_kfold(fold) = sqrt(mean((y_test - y_pred).^2));
                    r2_kfold(fold) = 1 - sum((y_test - y_pred).^2) / sum((y_test - mean(y_test)).^2);
                catch
                    rmse_kfold(fold) = NaN;
                    r2_kfold(fold) = NaN;
                end
            end
            
            % Store average results for this training size
            results(size_idx, :) = [n_train, nanmean(rmse_kfold), nanstd(rmse_kfold), nanmean(r2_kfold)];
        end
        
        % Store complete results for this seed
        all_results{seed_idx} = results;
        
   
    % Find optimal point for this seed (improved plateau detection)
    rmse_vals = results(:, 2);
    optimal_idx = length(rmse_vals); % Default to last point if no plateau found
    
    % Method: Find where curve truly plateaus
    % Requirements: 3 consecutive points where RMSE change is < 2% (absolute difference)
    consecutive_stable = 0;
    required_consecutive = 3; % Need 3 consecutive stable points
    
    for i = 1:(length(rmse_vals) - required_consecutive)
        % Check if next 3 points are all within 2% change
        all_stable = true;
        
        for j = 0:(required_consecutive - 1)
            if i + j + 1 <= length(rmse_vals)
                % Calculate absolute percentage change (ignores direction)
                abs_change_pct = abs((rmse_vals(i + j + 1) - rmse_vals(i + j)) / rmse_vals(i + j)) * 100;
                
                if abs_change_pct >= threshold_pct
                    all_stable = false;
                    break;
                end
            end
        end
        
        % If all 3 consecutive points are stable, this is the optimal point
        if all_stable
            optimal_idx = i;
            break;
        end
    end
    
    % Fallback: If no plateau found, find the point with smallest average change over next 3 points
    if optimal_idx == length(rmse_vals)
        min_avg_change = inf;
        
        for i = 1:(length(rmse_vals) - 3)
            % Calculate average absolute change over next 3 points
            total_change = 0;
            for j = 0:2
                if i + j + 1 <= length(rmse_vals)
                    total_change = total_change + abs((rmse_vals(i + j + 1) - rmse_vals(i + j)) / rmse_vals(i + j)) * 100;
                end
            end
            avg_change = total_change / 3;
            
            if avg_change < min_avg_change
                min_avg_change = avg_change;
                optimal_idx = i;
            end
        end
    end
    
    % Store optimal values for this seed
    optimal_points_per_seed(seed_idx) = results(optimal_idx, 1);
    optimal_rmse_per_seed(seed_idx) = results(optimal_idx, 2);
    optimal_r2_per_seed(seed_idx) = results(optimal_idx, 4);
    
    fprintf('  → Optimal: %d points (RMSE: %.2f, R²: %.4f)\n', ...
            optimal_points_per_seed(seed_idx), optimal_rmse_per_seed(seed_idx), ...
            optimal_r2_per_seed(seed_idx));
    end
    % Calculate mean and std learning curve across all seeds
    mean_learning_curve = zeros(length(train_sizes), 1);
    std_learning_curve = zeros(length(train_sizes), 1);
    mean_r2_curve = zeros(length(train_sizes), 1);
    
    for size_idx = 1:length(train_sizes)
        rmse_across_seeds = zeros(n_seeds, 1);
        r2_across_seeds = zeros(n_seeds, 1);
        
        for seed_idx = 1:n_seeds
            rmse_across_seeds(seed_idx) = all_results{seed_idx}(size_idx, 2);
            r2_across_seeds(seed_idx) = all_results{seed_idx}(size_idx, 4);
        end
        
        mean_learning_curve(size_idx) = nanmean(rmse_across_seeds);
        std_learning_curve(size_idx) = nanstd(rmse_across_seeds);
        mean_r2_curve(size_idx) = nanmean(r2_across_seeds);
    end
    
    % Find optimal point from aggregated curve
    optimal_idx_aggregated = length(mean_learning_curve);
    required_consecutive = 3;
    
    for i = 1:(length(mean_learning_curve) - required_consecutive)
        all_stable = true;
        
        for j = 0:(required_consecutive - 1)
            if i + j + 1 <= length(mean_learning_curve)
                abs_change_pct = abs((mean_learning_curve(i + j + 1) - mean_learning_curve(i + j)) / mean_learning_curve(i + j)) * 100;
                
                if abs_change_pct >= threshold_pct
                    all_stable = false;
                    break;
                end
            end
        end
        
        if all_stable
            optimal_idx_aggregated = i;
            break;
        end
    end
    
    % Fallback for aggregated curve
    if optimal_idx_aggregated == length(mean_learning_curve)
        min_avg_change = inf;
        
        for i = 1:(length(mean_learning_curve) - 3)
            total_change = 0;
            for j = 0:2
                if i + j + 1 <= length(mean_learning_curve)
                    total_change = total_change + abs((mean_learning_curve(i + j + 1) - mean_learning_curve(i + j)) / mean_learning_curve(i + j)) * 100;
                end
            end
            avg_change = total_change / 3;
            
            if avg_change < min_avg_change
                min_avg_change = avg_change;
                optimal_idx_aggregated = i;
            end
        end
    end
    
    optimal_n_aggregated = train_sizes(optimal_idx_aggregated);
    
    %% Statistics on Optimal Points
    fprintf('--- Optimal Training Points Statistics ---\n');
    fprintf('Mean:                  %.2f points\n', mean(optimal_points_per_seed));
    fprintf('Median:                %.0f points\n', median(optimal_points_per_seed));
    fprintf('Mode (most frequent):  %.0f points\n', mode(optimal_points_per_seed));
    fprintf('Std Deviation:         %.2f points\n', std(optimal_points_per_seed));
    fprintf('Range:                 %d to %d points\n', min(optimal_points_per_seed), max(optimal_points_per_seed));
    fprintf('Coefficient of Var:    %.2f%%\n\n', (std(optimal_points_per_seed)/mean(optimal_points_per_seed))*100);
    
    fprintf('*** RECOMMENDED (Aggregated Curve): %d points ***\n', optimal_n_aggregated);
    fprintf('  RMSE: %.2f ± %.2f\n', mean_learning_curve(optimal_idx_aggregated), std_learning_curve(optimal_idx_aggregated));
    fprintf('  R²:   %.4f\n', mean_r2_curve(optimal_idx_aggregated));
    fprintf('  Rationale: 3 consecutive points with < %.1f%% RMSE change\n\n', threshold_pct);
    
    fprintf('--- Performance at Optimal Points ---\n');
    fprintf('RMSE:  %.2f ± %.2f\n', mean(optimal_rmse_per_seed), std(optimal_rmse_per_seed));
    fprintf('R²:    %.4f ± %.4f\n\n', mean(optimal_r2_per_seed), std(optimal_r2_per_seed));
    
    fprintf('--- Frequency Distribution ---\n');
    unique_optimal = unique(optimal_points_per_seed);
    for i = 1:length(unique_optimal)
        count = sum(optimal_points_per_seed == unique_optimal(i));
        percentage = (count / n_seeds) * 100;
        fprintf('%2d points: %2d times (%.1f%%)\n', unique_optimal(i), count, percentage);
    end
    
    %% Verification: Full Dataset with 5-Fold CV
    fprintf('\n==============================================================\n');
    fprintf('VERIFICATION: FULL DATASET (n=25) - 5-FOLD CV\n');
    fprintf('==============================================================\n\n');
    
    % Use a fixed seed for reproducibility
    rng(987); % Same seed as Original comparison code
    
    % 5-fold CV
    cv = cvpartition(length(y), 'KFold', 5);
    rmse_cv = zeros(5, 1);
    r2_cv = zeros(5, 1);
    y_actual_all = [];
    y_pred_all = [];
    
    for i = 1:5
        trainIdx = training(cv, i);
        testIdx = test(cv, i);
        
        mdl = fitrgp(X(trainIdx, :), y(trainIdx), 'Standardize', true);
        y_pred = predict(mdl, X(testIdx, :));
        
        y_actual_all = [y_actual_all; y(testIdx)];
        y_pred_all = [y_pred_all; y_pred];
        
        rmse_cv(i) = sqrt(mean((y(testIdx) - y_pred).^2));
        r2_cv(i) = 1 - sum((y(testIdx) - y_pred).^2) / sum((y(testIdx) - mean(y(testIdx))).^2);
    end
    
    fprintf('5-Fold CV Results (seed=987, matching Original model comparison):\n');
    fprintf('  RMSE: %.2f ± %.2f\n', mean(rmse_cv), std(rmse_cv));
    fprintf('  R²:   %.4f ± %.4f\n\n', mean(r2_cv), std(r2_cv));
    
    %% Comprehensive Visualization
    figure('Position', [50, 50, 1600, 1000]);
    
    % Plot 1: Individual Learning Curves from All Seeds
    subplot(2, 3, 1);
    hold on; grid on; box on;
    colors = lines(n_seeds);
    for seed_idx = 1:n_seeds
        results = all_results{seed_idx};
        plot(results(:,1), results(:,2), '-', 'LineWidth', 1.2, 'Color', [colors(seed_idx,:) 0.3]);
        % Mark optimal point
        opt_n = optimal_points_per_seed(seed_idx);
        opt_idx = find(results(:,1) == opt_n);
        if ~isempty(opt_idx)
            plot(opt_n, results(opt_idx, 2), 'o', 'MarkerSize', 8, ...
                 'Color', colors(seed_idx,:), 'MarkerFaceColor', colors(seed_idx,:));
        end
    end
    xlabel('Number of Training Points', 'FontSize', 11, 'FontWeight', 'bold');
    ylabel('RMSE', 'FontSize', 11, 'FontWeight', 'bold');
    title('Learning Curves - All Seeds (○ = Optimal)', 'FontSize', 12, 'FontWeight', 'bold');
    set(gca, 'FontSize', 10);
    
    % Plot 2: Aggregated Learning Curve with Confidence Band
    subplot(2, 3, 2);
    hold on; grid on; box on;
    
    % Shaded confidence band
    x_fill = [train_sizes, fliplr(train_sizes)];
    y_fill = [mean_learning_curve + std_learning_curve; ...
              flipud(mean_learning_curve - std_learning_curve)];
    fill(x_fill, y_fill, [0 0.4470 0.7410], 'FaceAlpha', 0.3, 'EdgeColor', 'none');
    
    % Mean curve
    plot(train_sizes, mean_learning_curve, '-', 'LineWidth', 3, 'Color', [0 0.4470 0.7410]);
    
    % Mark optimal point
    plot(optimal_n_aggregated, mean_learning_curve(optimal_idx_aggregated), ...
         'r*', 'MarkerSize', 20, 'LineWidth', 3);
    
    xlabel('Number of Training Points', 'FontSize', 11, 'FontWeight', 'bold');
    ylabel('RMSE', 'FontSize', 11, 'FontWeight', 'bold');
    title('Aggregated Learning Curve (Mean ± SD)', 'FontSize', 12, 'FontWeight', 'bold');
    legend('±1 SD', 'Mean RMSE', sprintf('Optimal (n=%d)', optimal_n_aggregated), ...
           'Location', 'best', 'FontSize', 9);
    set(gca, 'FontSize', 10);
    
    % Plot 3: R² vs Training Size
    subplot(2, 3, 3);
    hold on; grid on; box on;
    plot(train_sizes, mean_r2_curve, '-o', 'LineWidth', 2.5, 'MarkerSize', 8, ...
         'Color', [0.8500 0.3250 0.0980], 'MarkerFaceColor', [0.8500 0.3250 0.0980]);
    plot(optimal_n_aggregated, mean_r2_curve(optimal_idx_aggregated), ...
         'r*', 'MarkerSize', 20, 'LineWidth', 3);
    xlabel('Number of Training Points', 'FontSize', 11, 'FontWeight', 'bold');
    ylabel('R² Score', 'FontSize', 11, 'FontWeight', 'bold');
    title('R² vs Training Size', 'FontSize', 12, 'FontWeight', 'bold');
    ylim([0 1]);
    set(gca, 'FontSize', 10);
    
    % Plot 4: Histogram of Optimal Points
    subplot(2, 3, 4);
    histogram(optimal_points_per_seed, 'BinWidth', 1, 'FaceColor', [0.4660 0.6740 0.1880], ...
              'EdgeColor', 'k', 'LineWidth', 1.5);
    hold on;
    xline(median(optimal_points_per_seed), 'b--', 'LineWidth', 2, ...
          'Label', sprintf('Median=%d', median(optimal_points_per_seed)), ...
          'LabelVerticalAlignment', 'top', 'FontSize', 9);
    xline(optimal_n_aggregated, 'r-', 'LineWidth', 3, ...
          'Label', sprintf('Recommended=%d', optimal_n_aggregated), ...
          'LabelVerticalAlignment', 'bottom', 'FontSize', 10, 'FontWeight', 'bold');
    xlabel('Optimal Number of Training Points', 'FontSize', 11, 'FontWeight', 'bold');
    ylabel('Frequency', 'FontSize', 11, 'FontWeight', 'bold');
    title('Distribution of Optimal Points Across Seeds', 'FontSize', 12, 'FontWeight', 'bold');
    grid on;
    set(gca, 'FontSize', 10);
    
    % Plot 5: RMSE Improvement Rate
    subplot(2, 3, 5);
    hold on; grid on; box on;
    improvement = zeros(length(mean_learning_curve)-1, 1);
    for i = 1:length(mean_learning_curve)-1
        improvement(i) = (mean_learning_curve(i) - mean_learning_curve(i+1)) / mean_learning_curve(i) * 100;
    end
    bar(train_sizes(2:end), improvement, 'FaceColor', [0.4940 0.1840 0.5560], ...
        'EdgeColor', 'k', 'LineWidth', 1.5);
    plot([train_sizes(2) train_sizes(end)], [threshold_pct threshold_pct], ...
         'r--', 'LineWidth', 2.5);
    xlabel('Number of Training Points', 'FontSize', 11, 'FontWeight', 'bold');
    ylabel('RMSE Improvement (%)', 'FontSize', 11, 'FontWeight', 'bold');
    title('RMSE Improvement Rate', 'FontSize', 12, 'FontWeight', 'bold');
    legend('Improvement', sprintf('%.1f%% Threshold', threshold_pct), ...
           'Location', 'best', 'FontSize', 9);
    set(gca, 'FontSize', 10);
    
    % Plot 6: Actual vs Predicted (Full Dataset, 5-Fold CV)
    subplot(2, 3, 6);
    hold on; grid on; box on;
    scatter(y_actual_all, y_pred_all, 100, 'filled', ...
            'MarkerFaceColor', [0 0.4470 0.7410], 'MarkerEdgeColor', 'k', 'LineWidth', 1.5);
    plot([min(y) max(y)], [min(y) max(y)], 'r--', 'LineWidth', 2.5);
    xlabel('Actual Young''s Modulus', 'FontSize', 11, 'FontWeight', 'bold');
    ylabel('Predicted Young''s Modulus', 'FontSize', 11, 'FontWeight', 'bold');
    title(sprintf('Full Dataset (n=25, 5-Fold CV)\nRMSE=%.2f, R²=%.4f', ...
          mean(rmse_cv), mean(r2_cv)), 'FontSize', 12, 'FontWeight', 'bold');
    axis equal;
    xlim([min(y)-1000 max(y)+1000]);
    ylim([min(y)-1000 max(y)+1000]);
    legend('Predictions', 'Perfect Fit', 'Location', 'southeast', 'FontSize', 9);
    set(gca, 'FontSize', 10);
    
    sgtitle('GPR Optimal Training Points - Multi-Seed Analysis', 'FontSize', 16, 'FontWeight', 'bold');
    
    %% Final Recommendation
    fprintf('\n==============================================================\n');
    fprintf('FINAL RECOMMENDATION\n');
    fprintf('==============================================================\n\n');
    
    cv_percent = (std(optimal_points_per_seed)/mean(optimal_points_per_seed))*100;
    
    fprintf('RECOMMENDED OPTIMAL TRAINING SIZE: %d points\n\n', optimal_n_aggregated);
    
    fprintf('Reasoning:\n');
    fprintf('  • This is the point where RMSE stabilizes\n');
    fprintf('  • Next 3 consecutive points show < %.1f%% change\n', threshold_pct);
    fprintf('  • Beyond this point, additional data provides minimal benefit\n\n');
    
    fprintf('Supporting Statistics:\n');
    fprintf('  • Aggregated curve optimal: %d points\n', optimal_n_aggregated);
    fprintf('  • Median across %d seeds: %d points\n', n_seeds, median(optimal_points_per_seed));
    fprintf('  • Mean ± SD: %.1f ± %.1f points\n', mean(optimal_points_per_seed), std(optimal_points_per_seed));
    fprintf('  • Coefficient of variation: %.2f%% (%s)\n', cv_percent, ...
            ternary(cv_percent < 10, 'Excellent stability', ...
            ternary(cv_percent < 20, 'Good stability', 'Moderate variability')));
    fprintf('\nPerformance at Recommended Size (n=%d):\n', optimal_n_aggregated);
    fprintf('  • RMSE: %.2f ± %.2f\n', mean_learning_curve(optimal_idx_aggregated), std_learning_curve(optimal_idx_aggregated));
    fprintf('  • R²: %.4f\n', mean_r2_curve(optimal_idx_aggregated));
    fprintf('\nComparison - At Median Size (n=%d):\n', median(optimal_points_per_seed));
    fprintf('  • RMSE: %.2f ± %.2f\n', mean(optimal_rmse_per_seed), std(optimal_rmse_per_seed));
    fprintf('  • R²: %.4f ± %.4f\n', mean(optimal_r2_per_seed), std(optimal_r2_per_seed));
    fprintf('  • Further data provides < %.1f%% RMSE improvement\n', threshold_pct);
    
    fprintf('\n==============================================================\n');
    fprintf('ANALYSIS COMPLETE - Results are reproducible with fixed seeds\n');
    fprintf('==============================================================\n');
    
    %% Helper function
    function result = ternary(condition, true_val, false_val)
        if condition
            result = true_val;
        else
            result = false_val;
        end
    end