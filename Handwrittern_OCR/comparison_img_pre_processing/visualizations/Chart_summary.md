## [Chart 1: Similarity comparsion](./accuracy_comparison.png)

- **Left**: Context similarity (Best: Bilateral_CLAHE 79%, Current: 53%)
- **Right**: Keyword recall (Best Bilateral_CLAHE 72%, Current: 67%)

## [Chart 2: Performace of each question (Q1 & 2)](./detailed_question_comparison.png)

- The comparsion of Q1 and Q2 in recongition
- Bilateral_CLAHE preform better in each question.

## [Chart 3: Rank of each pre-processing](./method_ranking.png)

- Bilateral_CLAHE better than current pre-processing method 48%
- Top 3
  - Bilateral_CLAHE 
  - Denoising_Only
  - Over_Sharpen

## Action
Switch to "Bilateral_CLAHE", according to the analysis it can significatly increase the accuracy to 79%.

