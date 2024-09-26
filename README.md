# Machine-learning for the prediction of one-year seizure recurrence based on routine electroencephalography

Link to article: [Machine-learning for the prediction of one-year seizure recurrence based on routine electroencephalography](https://www.nature.com/articles/s41598-023-39799-8).

By [Émile Lemoine](https://www.researchgate.net/profile/Emile-Lemoine-2),<sup>1,2,3</sup> Denahin Toffa,<sup>1,3</sup> Geneviève-Pelletier McDuff,<sup>1,3</sup> An Qi Xu,<sup>3</sup> Mezen Jemel,<sup>1,3</sup> Jean-Daniel Tessier,<sup>1,3</sup> Frédéric Lesage,<sup>2,4</sup> Dang Khoa Nguyen,<sup>1,3</sup> and Elie Bou Assi.<sup>1,3</sup>

<sup>1</sup>Department of Neurosciences, Université de Montréal, Montréal, Qc, Canada. <sup>2</sup>Institute of Biomedical Engineering, École Polytechnique de Montréal, Montréal, Qc, Canada. <sup>3</sup> Centre de Recherche du CHUM (CRCHUM), Montréal, Qc, Canada. <sup>4</sup> Centre de Recherche de l’institut de Cardiologie de Montréal, Montréal, Qc, Canada.

![EEG processing](./Figures/EEG_processing.png)

## Abstract

Predicting seizure recurrence risk is critical to the diagnosis and management of epilepsy. Routine electroencephalography (EEG) is a cornerstone of the estimation of seizure recurrence risk. However, EEG interpretation relies on the visual identification of interictal epileptiform discharges (IEDs) by neurologists, with limited sensitivity. Automated processing of EEG could increase its diagnostic yield and accessibility. The main objective was to develop a prediction model based on automated EEG processing to predict one‑year seizure recurrence in patients undergoing routine EEG. We retrospectively selected a consecutive cohort of 517 patients undergoing routine EEG at our institution (training set) and a separate, temporally shifted cohort of 261 patients (testing set). We developed an automated processing pipeline to extract linear and non‑linear features from the EEGs. We trained machine learning algorithms on multichannel EEG segments to predict one‑year seizure recurrence. We evaluated the impact of IEDs and clinical confounders on performances and validated the performances on the testing set. The receiver operating characteristic area‑under‑the‑curve for seizure recurrence after EEG in the testing set was 0.63 (95% CI 0.55–0.71). Predictions were still significantly above chance in EEGs with no IEDs. Our findings suggest that there are changes other than IEDs in the EEG signal embodying seizure propensity.

## Information

This repository is for reference purpose only. The code is not actively maintained. We are working on a Python library for the analysis and classification of interictal routine EEG data (not available at the moment).

## Contact

For any questions, please contact the corresponding author or submit an issue.

## References

```bibtex
@article{lemoine2023b,
  title = {Machine-Learning for the Prediction of One-Year Seizure Recurrence Based on Routine Electroencephalography},
  author = {Lemoine, Émile and Toffa, Denahin and Pelletier-Mc Duff, Geneviève and Xu, An Qi and Jemel, Mezen and Tessier, Jean-Daniel and Lesage, Frédéric and Nguyen, Dang K. and Bou Assi, Elie},
  date = {2023-08-04},
  journaltitle = {Scientific Reports},
  volume = {13},
  number = {1},
  pages = {12650},
  issn = {2045-2322},
  doi = {10.1038/s41598-023-39799-8},
  url = {https://www.nature.com/articles/s41598-023-39799-8},
}
```

Lemoine, É., Toffa, D., Pelletier-Mc Duff, G. et al. Machine-learning for the prediction of one-year seizure recurrence based on routine electroencephalography. Sci Rep 13, 12650 (2023). https://doi.org/10.1038/s41598-023-39799-8
