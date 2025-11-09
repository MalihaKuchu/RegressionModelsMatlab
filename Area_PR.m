%% Multi-Seed Training Point Location Finder - Polynomial Regression
% Analyzes which training points are selected across multiple seeds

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

%% Configuration
optimal_n_train = input('Enter the optimal number of training points: ');
seeds_to_test = [1, 25, 42, 89, 123, 359, 456, 685, 789, 1478, 2024, 2567, 3141, 4999, 5678, 8354, 9999, 11099, 12345, 13456];
n_seeds = length(seeds_to_test);

fprintf('\n==============================================================\n');
fprintf('MULTI-SEED TRAINING POINT LOCATION ANALYSIS\n');
fprintf('MODEL: POLYNOMIAL REGRESSION (DEGREE 2)\n');
fprintf('==============================================================\n\n');
fprintf('Optimal training size: %d points\n', optimal_n_train);
fprintf('Testing %d different seeds...\n\n', n_seeds);

%% Storage
train_sizes = 3:1:20;
n_iterations = 100;
optimal_size_idx = find(train_sizes == optimal_n_train);

% Store results for each seed
all_train_indices = cell(n_seeds, 1);
all_test_indices = cell(n_seeds, 1);
all_rmse = zeros(n_seeds, 1);
selection_frequency = zeros(25, 1); % Count how often each point is selected

%% Run for each seed
for seed_idx = 1:n_seeds
    current_seed = seeds_to_test(seed_idx);
    fprintf('Processing seed %d (%d/%d)...\n', current_seed, seed_idx, n_seeds);
    
    rng(current_seed);
    
    % Skip to optimal training size
    total_perms_before = (optimal_size_idx - 1) * n_iterations;
    for skip = 1:total_perms_before
        randperm(length(y));
    end
    
    % Collect all iterations at optimal size
    temp_train_indices = cell(n_iterations, 1);
    temp_test_indices = cell(n_iterations, 1);
    temp_rmse = zeros(n_iterations, 1);
    
    for iter = 1:n_iterations
        rand_idx = randperm(length(y));
        train_idx = rand_idx(1:optimal_n_train);
        test_idx = rand_idx(optimal_n_train+1:end);
        
        temp_train_indices{iter} = sort(train_idx);
        temp_test_indices{iter} = sort(test_idx);
        
        % Calculate RMSE - Polynomial Regression
        X_train = X(train_idx, :);
        y_train = y(train_idx);
        X_test = X(test_idx, :);
        y_test = y(test_idx);
        
        % Create polynomial features
        X_poly_train = [X_train, X_train(:,1).^2, X_train(:,2).^2, X_train(:,1).*X_train(:,2)];
        X_poly_test = [X_test, X_test(:,1).^2, X_test(:,2).^2, X_test(:,1).*X_test(:,2)];
        
        mdl_pr = fitlm(X_poly_train, y_train);
        y_pred_pr = predict(mdl_pr, X_poly_test);
        temp_rmse(iter) = sqrt(mean((y_test - y_pred_pr).^2));
    end
    
    % Find median RMSE iteration
    [~, median_iter] = min(abs(temp_rmse - median(temp_rmse)));
    
    % Store results for this seed
    all_train_indices{seed_idx} = temp_train_indices{median_iter};
    all_test_indices{seed_idx} = temp_test_indices{median_iter};
    all_rmse(seed_idx) = temp_rmse(median_iter);
    
    % Update frequency count
    for idx = all_train_indices{seed_idx}
        selection_frequency(idx) = selection_frequency(idx) + 1;
    end
    
    fprintf('  RMSE: %.2f, Training indices: ', all_rmse(seed_idx));
    fprintf('%d ', all_train_indices{seed_idx});
    fprintf('\n');
end

%% Statistical Analysis
fprintf('\n==============================================================\n');
fprintf('SELECTION FREQUENCY ANALYSIS\n');
fprintf('==============================================================\n\n');

% Calculate selection percentage
selection_percentage = (selection_frequency / n_seeds) * 100;

fprintf('Point Selection Frequency (Sorted by Frequency):\n\n');
fprintf('%-5s | %-6s | %-6s | %-10s | %s\n', 'Index', 'Length', 'Thick', 'Selected', 'Percentage');
fprintf('----------------------------------------------------------------\n');

% Sort by frequency
[sorted_freq, sorted_idx] = sort(selection_frequency, 'descend');
for i = 1:length(sorted_idx)
    idx = sorted_idx(i);
    fprintf('%-5d | %-6.2f | %-6.2f | %-10d | %.1f%%\n', ...
            idx, strut_length(idx), strut_thickness(idx), ...
            sorted_freq(i), selection_percentage(idx));
end

% Identify consistently selected vs rarely selected points
fprintf('\n--- Point Categories ---\n');
always_selected = find(selection_frequency == n_seeds);
often_selected = find(selection_frequency >= n_seeds * 0.6 & selection_frequency < n_seeds);
sometimes_selected = find(selection_frequency > 0 & selection_frequency < n_seeds * 0.6);
never_selected = find(selection_frequency == 0);

fprintf('Always selected (100%%):     %d points\n', length(always_selected));
fprintf('Often selected (≥60%%):      %d points\n', length(often_selected));
fprintf('Sometimes selected (<60%%):  %d points\n', length(sometimes_selected));
fprintf('Never selected:              %d points\n', length(never_selected));

if ~isempty(always_selected)
    fprintf('\nPoints ALWAYS selected: ');
    fprintf('%d ', always_selected);
    fprintf('\n');
end

if ~isempty(never_selected)
    fprintf('Points NEVER selected: ');
    fprintf('%d ', never_selected);
    fprintf('\n');
end

%% Distribution Analysis Across Seeds
fprintf('\n==============================================================\n');
fprintf('DISTRIBUTION CONSISTENCY ACROSS SEEDS\n');
fprintf('==============================================================\n\n');

unique_lengths = unique(strut_length);
unique_thickness = unique(strut_thickness);

% Calculate distribution variability
length_distributions = zeros(n_seeds, length(unique_lengths));
thickness_distributions = zeros(n_seeds, length(unique_thickness));

for seed_idx = 1:n_seeds
    train_idx = all_train_indices{seed_idx};
    for i = 1:length(unique_lengths)
        length_distributions(seed_idx, i) = sum(strut_length(train_idx) == unique_lengths(i));
    end
    for i = 1:length(unique_thickness)
        thickness_distributions(seed_idx, i) = sum(strut_thickness(train_idx) == unique_thickness(i));
    end
end

fprintf('Distribution by Strut Length (mean ± SD):\n');
for i = 1:length(unique_lengths)
    fprintf('  Length %.2f: %.1f ± %.1f points\n', unique_lengths(i), ...
            mean(length_distributions(:, i)), std(length_distributions(:, i)));
end

fprintf('\nDistribution by Strut Thickness (mean ± SD):\n');
for i = 1:length(unique_thickness)
    fprintf('  Thickness %.2f: %.1f ± %.1f points\n', unique_thickness(i), ...
            mean(thickness_distributions(:, i)), std(thickness_distributions(:, i)));
end

%% Performance Variability
fprintf('\n==============================================================\n');
fprintf('PERFORMANCE ACROSS SEEDS\n');
fprintf('==============================================================\n\n');

fprintf('RMSE Statistics:\n');
fprintf('  Mean:   %.2f\n', mean(all_rmse));
fprintf('  Median: %.2f\n', median(all_rmse));
fprintf('  Std:    %.2f\n', std(all_rmse));
fprintf('  Range:  %.2f to %.2f\n', min(all_rmse), max(all_rmse));
fprintf('  CV:     %.2f%%\n', (std(all_rmse) / mean(all_rmse)) * 100);

%% Visualization
figure('Position', [50, 50, 1400, 900]);

% Plot 1: Selection Frequency Heatmap
subplot(2, 3, 1);
bar(1:25, selection_frequency, 'FaceColor', [0 0.4470 0.7410], 'EdgeColor', 'k', 'LineWidth', 1.5);
hold on;
yline(n_seeds * 0.6, 'r--', 'LineWidth', 2, 'Label', '60% Threshold');
xlabel('Data Point Index', 'FontSize', 11, 'FontWeight', 'bold');
ylabel('Times Selected', 'FontSize', 11, 'FontWeight', 'bold');
title('Selection Frequency Across All Seeds', 'FontSize', 12, 'FontWeight', 'bold');
grid on;
set(gca, 'FontSize', 10);

% Plot 2: Selection Percentage
subplot(2, 3, 2);
bar(1:25, selection_percentage, 'FaceColor', [0.4660 0.6740 0.1880], 'EdgeColor', 'k', 'LineWidth', 1.5);
xlabel('Data Point Index', 'FontSize', 11, 'FontWeight', 'bold');
ylabel('Selection Percentage (%)', 'FontSize', 11, 'FontWeight', 'bold');
title('Percentage of Seeds Selecting Each Point', 'FontSize', 12, 'FontWeight', 'bold');
grid on;
set(gca, 'FontSize', 10);

% Plot 3: Length Distribution Variability
subplot(2, 3, 3);
boxplot(length_distributions, 'Labels', unique_lengths, 'Colors', [0 0.4470 0.7410]);
xlabel('Strut Length', 'FontSize', 11, 'FontWeight', 'bold');
ylabel('Number of Training Points', 'FontSize', 11, 'FontWeight', 'bold');
title('Length Distribution Across Seeds', 'FontSize', 12, 'FontWeight', 'bold');
grid on;
set(gca, 'FontSize', 10);

% Plot 4: Thickness Distribution Variability
subplot(2, 3, 4);
boxplot(thickness_distributions, 'Labels', unique_thickness, 'Colors', [0.4660 0.6740 0.1880]);
xlabel('Strut Thickness', 'FontSize', 11, 'FontWeight', 'bold');
ylabel('Number of Training Points', 'FontSize', 11, 'FontWeight', 'bold');
title('Thickness Distribution Across Seeds', 'FontSize', 12, 'FontWeight', 'bold');
grid on;
set(gca, 'FontSize', 10);

% Plot 5: 2D Spatial Distribution with Frequency
subplot(2, 3, 5);
scatter(strut_length, strut_thickness, 200, selection_frequency, 'filled', ...
        'MarkerEdgeColor', 'k', 'LineWidth', 1.5);
colorbar;
colormap(jet);
xlabel('Strut Length', 'FontSize', 11, 'FontWeight', 'bold');
ylabel('Strut Thickness', 'FontSize', 11, 'FontWeight', 'bold');
title('Spatial Selection Frequency', 'FontSize', 12, 'FontWeight', 'bold');
grid on;
set(gca, 'FontSize', 10);

% Plot 6: RMSE Across Seeds
subplot(2, 3, 6);
bar(1:n_seeds, all_rmse, 'FaceColor', [0.8500 0.3250 0.0980], 'EdgeColor', 'k', 'LineWidth', 1.5);
hold on;
yline(mean(all_rmse), 'r--', 'LineWidth', 2, 'Label', 'Mean RMSE');
xlabel('Seed Index', 'FontSize', 11, 'FontWeight', 'bold');
ylabel('RMSE', 'FontSize', 11, 'FontWeight', 'bold');
title('Performance Across Seeds', 'FontSize', 12, 'FontWeight', 'bold');
legend('Location', 'best');
grid on;
set(gca, 'FontSize', 10);

sgtitle('Multi-Seed Training Point Location Analysis - Polynomial Regression', 'FontSize', 16, 'FontWeight', 'bold');

%% RECOMMENDATION: Which N Points to Use
fprintf('\n==============================================================\n');
fprintf('RECOMMENDED TRAINING POINTS FOR FINAL MODEL\n');
fprintf('==============================================================\n\n');

fprintf('Based on %d seeds analysis, the recommended %d training points are:\n\n', n_seeds, optimal_n_train);

% Sort by selection frequency and pick top N
[~, ranked_indices] = sort(selection_frequency, 'descend');
recommended_points = ranked_indices(1:optimal_n_train);
recommended_points = sort(recommended_points); % Sort by index for display

fprintf('Recommended Training Point Indices: ');
fprintf('%d ', recommended_points);
fprintf('\n\n');

fprintf('%-5s | %-13s | %-15s | %-15s | %-12s\n', 'Index', 'Strut Length', 'Strut Thickness', 'Young''s Modulus', 'Selected (%)');
fprintf('--------------------------------------------------------------------------------------------\n');
for i = 1:length(recommended_points)
    idx = recommended_points(i);
    fprintf('%-5d | %-13.2f | %-15.2f | %-15.2f | %-12.1f\n', ...
            idx, strut_length(idx), strut_thickness(idx), youngs_modulus(idx), ...
            selection_percentage(idx));
end

% Remaining points (for testing/validation)
remaining_points = setdiff(1:25, recommended_points);
fprintf('\n--- Remaining Points (For Testing/Validation) ---\n');
fprintf('Test Point Indices: ');
fprintf('%d ', remaining_points);
fprintf('\n\n');

% Analyze distribution of recommended points
fprintf('\n--- Distribution of Recommended Training Points ---\n\n');

rec_length_dist = zeros(length(unique_lengths), 1);
for i = 1:length(unique_lengths)
    rec_length_dist(i) = sum(strut_length(recommended_points) == unique_lengths(i));
end

fprintf('By Strut Length:\n');
for i = 1:length(unique_lengths)
    fprintf('  Length %.2f: %d points (out of 5 available)\n', unique_lengths(i), rec_length_dist(i));
end

rec_thickness_dist = zeros(length(unique_thickness), 1);
for i = 1:length(unique_thickness)
    rec_thickness_dist(i) = sum(strut_thickness(recommended_points) == unique_thickness(i));
end

fprintf('\nBy Strut Thickness:\n');
for i = 1:length(unique_thickness)
    fprintf('  Thickness %.2f: %d points (out of 5 available)\n', unique_thickness(i), rec_thickness_dist(i));
end

% Coverage analysis
fprintf('\n--- Coverage Analysis ---\n');
fprintf('Strut Length Coverage:    %.1f%% (%.2f to %.2f)\n', ...
        (max(strut_length(recommended_points)) - min(strut_length(recommended_points))) / ...
        (max(strut_length) - min(strut_length)) * 100, ...
        min(strut_length(recommended_points)), max(strut_length(recommended_points)));
fprintf('Strut Thickness Coverage: %.1f%% (%.2f to %.2f)\n', ...
        (max(strut_thickness(recommended_points)) - min(strut_thickness(recommended_points))) / ...
        (max(strut_thickness) - min(strut_thickness)) * 100, ...
        min(strut_thickness(recommended_points)), max(strut_thickness(recommended_points)));

% Verify with Polynomial Regression model
fprintf('\n--- Verification with Polynomial Regression Model ---\n');
X_train_rec = X(recommended_points, :);
y_train_rec = y(recommended_points);
X_test_rec = X(remaining_points, :);
y_test_rec = y(remaining_points);

% Create polynomial features
X_poly_train_rec = [X_train_rec, X_train_rec(:,1).^2, X_train_rec(:,2).^2, X_train_rec(:,1).*X_train_rec(:,2)];
X_poly_test_rec = [X_test_rec, X_test_rec(:,1).^2, X_test_rec(:,2).^2, X_test_rec(:,1).*X_test_rec(:,2)];

mdl_final = fitlm(X_poly_train_rec, y_train_rec);
y_pred_final = predict(mdl_final, X_poly_test_rec);
rmse_final = sqrt(mean((y_test_rec - y_pred_final).^2));
r2_final = 1 - sum((y_test_rec - y_pred_final).^2) / sum((y_test_rec - mean(y_test_rec)).^2);

fprintf('Test RMSE:  %.2f\n', rmse_final);
fprintf('Test R²:    %.4f\n', r2_final);

fprintf('\n==============================================================\n');
fprintf('==============================================================\n\n');
fprintf('%% Recommended training indices based on multi-seed analysis (PR)\n');
fprintf('train_indices = [');
fprintf('%d ', recommended_points);
fprintf('];\n\n');
fprintf('test_indices = [');
fprintf('%d ', remaining_points);
fprintf('];\n\n');

%% Additional Visualization - Recommended Points
figure('Position', [100, 100, 1200, 500]);

% Plot 1: 2D View of Recommended Points
subplot(1, 2, 1);
plot(strut_length, strut_thickness, 'o', 'MarkerSize', 6, 'Color', [0.7 0.7 0.7], 'LineWidth', 2);
hold on;
plot(strut_length(recommended_points), strut_thickness(recommended_points), ...
     'o', 'MarkerSize', 6, 'MarkerFaceColor', [0 0.4470 0.7410], 'MarkerEdgeColor', 'k', 'LineWidth', 2);
plot(strut_length(remaining_points), strut_thickness(remaining_points), ...
     'rx', 'MarkerSize', 6, 'LineWidth', 3);

% Add point labels
for i = 1:length(recommended_points)
    text(strut_length(recommended_points(i)), strut_thickness(recommended_points(i)), ...
         sprintf(' %d', recommended_points(i)), 'FontSize', 9, 'FontWeight', 'bold');
end

xlabel('Strut Length', 'FontSize', 12, 'FontWeight', 'bold');
ylabel('Strut Thickness', 'FontSize', 12, 'FontWeight', 'bold');
title('Recommended Training Points (PR)', 'FontSize', 14, 'FontWeight', 'bold');
legend('All Points', 'Training (Recommended)', 'Testing', 'Location', 'best');
grid on;
set(gca, 'FontSize', 11);

% Plot 2: 3D View with Young's Modulus
subplot(1, 2, 2);
plot3(strut_length, strut_thickness, youngs_modulus, 'o', 'MarkerSize', 6, 'Color', [0.7 0.7 0.7], 'LineWidth', 1.5);
hold on;
plot3(strut_length(recommended_points), strut_thickness(recommended_points), ...
      youngs_modulus(recommended_points), 'o', 'MarkerSize', 6, ...
      'MarkerFaceColor', [0 0.4470 0.7410], 'MarkerEdgeColor', 'k', 'LineWidth', 2);
plot3(strut_length(remaining_points), strut_thickness(remaining_points), ...
      youngs_modulus(remaining_points), 'rx', 'MarkerSize', 6, 'LineWidth', 3);

xlabel('Strut Length', 'FontSize', 12, 'FontWeight', 'bold');
ylabel('Strut Thickness', 'FontSize', 12, 'FontWeight', 'bold');
zlabel('Young''s Modulus', 'FontSize', 12, 'FontWeight', 'bold');
title('3D View: Recommended Training Points (PR)', 'FontSize', 14, 'FontWeight', 'bold');
legend('All Points', 'Training (Recommended)', 'Testing', 'Location', 'best');
grid on;
view(45, 30);
set(gca, 'FontSize', 11);

sgtitle(sprintf('Polynomial Regression - Use These %d Points for Training', optimal_n_train), ...
        'FontSize', 16, 'FontWeight', 'bold');

fprintf('\n==============================================================\n');
fprintf('ANALYSIS COMPLETE\n');
fprintf('==============================================================\n');