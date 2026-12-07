* SMS Spam Classifier
Small text classification script I put together to practice Naive Bayes with Scikit-learn. It takes sample SMS messages and predicts whether a text is spam or normal.

* Libraries used
- Python
- Pandas
- Scikit-learn

* How it works
- Loads a small set of labeled SMS texts (`1` for spam, `0` for normal) into a Pandas DataFrame
- Uses `CountVectorizer` to turn words into basic numerical counts
- Splits the data into training and test sets and trains a `MultinomialNB` model
- Prints the test accuracy and tests a sample message

* Running the code
Install the dependencies if you haven't already:

```bash
pip install pandas scikit-learn
python spam_detector.py
