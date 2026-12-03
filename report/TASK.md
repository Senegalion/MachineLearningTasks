Your task is to write a report in Latex containing summary of the experiments in this repository (task_1, task_2, task_3, task_4) conducted during the laboratories. As a result you should submit the following files:

 - report.pdf

The report.pdf file should contain maximum 7 pages (title page doesn't count) with:

- description and results (training/validation data) of nearest neighbour approach (task_1) (for this task we used a collaborative similarity, which was against the rules of the task, so it should be somehow noted in the report.)
- description and results (training/validation data) of decision tree approach (task_2)
- description and results (training/validation data) of random forest approach (task_2)
- description and results (training/validation data) of person similarity approach (task_3)
- description and results (training/validation data) of collaborative filtering approach (task_4)
- summary and comparison of results (test data/feedback)

Hints:

- In description of nearest neighbour approach the information about extracted (selected) features, about their normalization and about similarity measure should be provided.
- While presenting decision tree approach you should describe induction of single tree (e.g. what conditions were considered, how information gain was measured, when the induction process was stopped). This section should include an image showing how one induced tree (for one person) looks like.
- While presenting random forest approach you should describe working principles of random forest ensemble (e.g. how the diversity of ensemble members was assured, what was the procedure of results aggregation). This section should include images showing how sample induced trees in the fores (for one person) look like.
- Describing person similarity approach report how people were compared and how the final movie evaluation was calculated.
- Discussing collaborative filtering approach focus on the process of training and on methods ensuring the generalization abilities of the trained model (e.g. selection of feature space dimensionality).
- If in any approach some hyperparemeters had to be found, describe them and their selection process.

Presentation of results for every approach should be similar to make their comparison easier. The descriptions should be concise and easy to review and understand. 

Title: Machine Learning - Laboratory Tasks
Authors of the report: Bartosz Nowacki 264357 & Łukasz Pelikan 246946

Place the `report.tex` file in the `\report\` directory. Use `pdflatex` to generate the pdf from the .tex file.