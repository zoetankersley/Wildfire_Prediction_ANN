## About our project-
We created this project with the goal of predicting how large a fire would be when it starts given the conditions of the area, including the geography, weather, and nearby human factors. With tools like this, firefighters would be able to execute evacuations and their approach to fighting to contain it faster and minimize destruction. Our initial plan was to create a MLP model to predict the size of the fire, but ended with an MLP model that ranks fires from most to least threatening based on conditions. 


We started with a neural network that tried to guess how many acres each fire would burn. We trained the model by dividing the state of California into about 200 grid blocks (0.5° by 0.5°) and holding out whole blocks for validation and testing. However, our model was often far off what we were trying to predict. Additionally, since the vast majority of the fires were small, the model had a difficult time predicting the few large fires, which we would aim to categorize most successfully given their greater destruction.


Then, we tried sorting fires into five size groups in the hopes that the model would be able to more successfully classify the larger fires. That worked better across the groups than always guessing the most common size, but it still only recognized about 1 in 10 fires in the biggest group. Most fires in our data were small, so the models had very few examples of big fires to learn from. We realized we still needed to ask a simpler question.


Our new model asks “Will this fire reach 1,000 acres?” We trained it on California fires from 2016 to 2018 and tested it on fires from 2020, a temporal split instead of a geographic one. This matches how a watch list would be used: learn from past years, then rank new fires as they are reported. This model is a MLP model, and we compared it to random picking, logistic regression, random forest, and gradient boosting models. 


The MLP model was able to catch 27 fires when trained to flag the most dangerous 10% each day, when random picking would be expected to catch only about 11. However, we did find that some of our baseline models did perform better than our MLP model when given the same task, with the random forest catching 35 fires and the gradient boosting model catching 30. We also tested the baseline models on seven other pairs of training and test years, and with cross-validation that hid whole regions or whole years, to make sure the results were not specific to one year. We found that the model performance was mostly consistent with these tests. Because there were only 98 fires that reached 1,000 acres in 2020, differences of a few fires appear more significant but can be from randomness. 


Overall, we found it a difficult task to predict the danger of fire size in the state of California. In the future, it would be possible to experiment with more years to see if our models become more accurate. However, it can also be concluded that fire unpredictability and the sparse amount of data on large fires given their rarity makes this task require much more data than we currently have. 

