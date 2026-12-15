# SDA_project
SDA project about plagiarism

1. Parser - Done
2. General function to get Ngrams/ Find libraries - Done
3. Implement cosine similarity - Done
4. Test Ngrams (part of both, continue testing)
5. Compare files to find baseline similarity in the same language (subquestion 1)
6. Test size of Ngrams again (subquestion 2)
7. Implement semantic method (including research on which one etc.) - Nearly done
8. Check false positives (subquestion 3)
9. Test speed (subquestion 4) (REMOVE INPUT MOMENTS TO TEST THIS)
10. Make slides

## Research questions to be answered
Research question: How do different plagiarism detection methods compare to a cosine similarity baseline in terms of accuracy and runtime on the Webis-CPC-11 dataset?
<br>

Subquestion 1: What is the similarity between texts written in the same language?
<br>

Subquestion 2: At what size ngrams do lexical methods perform the most accurately?
<br>

Subquestion 3: Do lexical methods (only looking at words) miss more reworded paraphrases, while semantic methods (looking at the meaning of the words as well) create more false positives on texts about the same topic?
<br>

Subquestion 4: How much slower are semantic models than simpler methods like cosine similarity?
<br>


We use baseline ngram size n=3, the baseline value we got is 0.55

we also filtered the results of the paraphrased comparison on zero's and ones since this means the texts were exactly the same or the paraphrase was empty, meaning those values were not within the scope of our reseach and would skew the other data.

with n = 3 the mean is 0.848, the minimum is 0.010 and the maximum was 0.999. The time it took was just below 11 seconds

Semantic similarity between paraphrased texts took 4m42s

Semantic original files, mean = 0.459, min = 0.155, max 0.995
