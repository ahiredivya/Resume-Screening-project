#!/usr/bin/env python
# coding: utf-8

# In[1]:


import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns 


# In[2]:


df = pd.read_csv(r"C:\Users\admin\Downloads\UpdatedResumeDataSet.csv")


# In[3]:


df.head()


# In[4]:


df.shape


# ### Exploring Categories:
# 

# In[6]:


df['Category'].value_counts()


# In[7]:


plt.figure(figsize=(15,5))
sns.countplot(x='Category', data=df)
plt.xticks(rotation=90)
plt.show()


# In[8]:


df['Category'].unique()


# In[9]:


counts=df['Category'].value_counts()
labels=df['Category'].unique()
plt.figure(figsize=(15,7))

plt.pie(counts,labels=labels,autopct='%1.1f%%',shadow=True,colors=plt.cm.plasma(np.linspace(0,1,3)))
plt.show()


# ## Exploring Resume 

# In[11]:


df['Category'][0]


# In[12]:


df['Resume']


# In[13]:


df['Resume'][0]


# ## Cleaning Data :
# 

# In[15]:


import re
def cleanResume(txt):
    cleanText=re.sub(r'http\S+|www\S+|https\S+',' ',txt)             ### remove URLs
    cleanText=re.sub(r'#\S+',' ',cleanText)                        ### remove hashtags
    cleanText=re.sub(r'@\S+',' ',cleanText)                          ### remove mentions  
    cleanText=re.sub(r'\s+',' ',cleanText).strip()              ### remove newline, tabs and extra spaces
    cleanText = re.sub(r'[^\x00-\x7F]', ' ', cleanText)         ### remove non-ASCII chars
    return cleanText


# In[16]:


cleanResume("my #### #noorsaeed website like is this http://heloword and access it @gmail.com")


# In[17]:


df['Resume'][0]


# In[18]:


df['Resume']=df['Resume'].apply(lambda x:cleanResume(x))


# In[19]:


df['Resume'][0]


# ### Words into Categorical Values

# In[21]:


df['Category']


# In[22]:


from sklearn.preprocessing import LabelEncoder

le = LabelEncoder()


# In[23]:


le.fit(df['Category'])
df['Category']=le.transform(df['Category'])


# In[24]:


df.Category.unique()


# In[25]:


#(['Data Science', 'HR', 'Advocate', 'Arts', 'Web Designing',
#     'Mechanical Engineer', 'Sales', 'Health and fitness',
 #      'Civil Engineer', 'Java Developer', 'Business Analyst',
  #     'SAP Developer', 'Automation Testing', 'Electrical Engineering',
   #    'Operations Manager', 'Python Developer', 'DevOps Engineer',
    ##
    # dtype=object)


# ### Vactorization 

# In[26]:


from sklearn.feature_extraction.text import TfidfVectorizer
tfidf = TfidfVectorizer(stop_words='english')


reuiredTest = tfidf.fit_transform(df['Resume'])


# In[27]:


df


# ### Spliting 

# In[28]:


from sklearn.model_selection import train_test_split


# In[29]:


X_train, X_test, y_train, y_test = train_test_split(reuiredTest,df['Category'], test_size=0.2, random_state=42)


# In[30]:


X_train.shape


# In[31]:


X_test.shape


# ## Now let's train the model and print the classification report:

# In[33]:


from sklearn.multiclass import OneVsRestClassifier
from sklearn.linear_model import LogisticRegression

clf = OneVsRestClassifier(LogisticRegression(max_iter=1000))
clf.fit(X_train, y_train)
ypred = clf.predict(X_test)


# ### Prediction System

# In[35]:


import pickle 
pickle.dump(tfidf, open('tfidf.pkl', 'wb'))
pickle.dump(clf, open('clf.pkl', 'wb'))


# In[36]:


myresume=""" I am data scientist specializing in machine learning , deep learning and computer vision. 
With a strong background in mathematics,statistics,and programming, I am passionate about uncovering 
hidden patterns and insights in data.I have extensive experience in developing predictive models, implementing deep learning 
algorithms , and designing computer vision systems.My technical skills include proficiency in python,sklearn,TensorFlow, 
and PyTorch.What set me apart is my ability to effectivey communicate complex concepts to diverse audience.
I excel translating technical insights into actionable recommandations that drive informed decision-making.
If you're looking for a dedicated and vesatile data scientist to collaborate on impactful projects,I am 
egar to contribute my expertise.Let's harness the power of data together to unlock new possibilities
and shape a better future.
contact & sources
Email:611noorsaeed@gmail.com
GitHub:https://github.com/611noorsaeed
LinkedIn:https://www.linkrdin.com/in/noor-saeed654a23263
Blogs:https://medium.com/@611noorsaeed
Youtube:Artificial Intelligence
ABOUT ME
WORK EXPERIENCE 
SKILLS
NOOR SAEED
LANGUAGES
English 
Urdu
Hindi
I am a versatile data scientist with expertise in a wide
range of project , including machine learning, recccomandation systems, deep learning, and computer vision.Throughout my 
career , I have successfully developed and deployed various machine learning models
to solve complex problems and drive data-driven
decision-making
Machine learning 
Deep learning 
computer vision 
Recommandation systems
Data visualization 
Programming Languages(Python, SQL)
Data Preprocessing and Feature Engineering 
Statistical Analysis
Communication and collaboration
"""


# In[44]:


import pickle


# Load the trained classifier
clf=pickle.load(open('clf.pkl','rb'))

# Clean the input resume
cleaned_resume=cleanResume(myresume)

# Transform the cleaned resume using the trained TfidVectorizer
input_features = tfidf.transform([cleaned_resume]) 

#Make the prediction using the loaded classifier
prediction_id=clf.predict(input_features)[0]


#Map category ID to category name 
Category_mapping={
    15:"Java developer",
    23:"Testing",
    8:"Devlops Engineer",
    20:"Python developer",
    24:"Web designing",
    12:"HR",
    13:"Handoop",
    3:"Blockchain",
    10:"ETL Developer",
    18:"Operations Manager",
    6:"Data Science",
    22:"Sales",
    16:"Mechanical Engineering",
    1:"Arts",
    7:"Database",
    11:"Electrical Engineering",
    14:"Health and Fitness",
    19:"PMO",
    4:"Bussiness Analyst",
    9:"DotNet Developer",
    2:"Automation Testing",
    17:"Network security Engineer",
    21:"SAP Developer",
    5:"Civil Engineer",
    0:"Advocate",
}


category_name = Category_mapping.get(prediction_id, "Unknown")

print("Predicted category:",category_name)

print(prediction_id)


# In[65]:


import pickle
import re
import docx
import PyPDF2
import ipywidgets as widgets
from IPython.display import display, clear_output



# In[66]:


tfidf = pickle.load(open("tfidf.pkl", "rb"))
clf = pickle.load(open("clf.pkl", "rb"))


# In[67]:


# Resume cleaning function

def clean_resume(resume_text):
    resume_text = re.sub(r'http\S+\s*', ' ', resume_text)
    resume_text = re.sub(r'RT|cc', ' ', resume_text)
    resume_text = re.sub(r'#\S+', '', resume_text)
    resume_text = re.sub(r'@\S+', ' ', resume_text)
    resume_text = re.sub(r'[^A-Za-z0-9]+', ' ', resume_text)
    resume_text = re.sub(r'\s+', ' ', resume_text)
    return resume_text.lower()



# In[72]:


# File reading functions

def read_docx(file_path):
    doc = docx.Document(file_path)
    return " ".join([para.text for para in doc.paragraphs])

def read_pdf(file_path):
    pdf_reader = PyPDF2.PdfReader(file_path)
    text = ""
    for page in pdf_reader.pages:
        text += page.extract_text()
    return text

def read_txt(file_path):
    with open(file_path, "r", encoding="utf-8") as f:
        return f.read()
     
    
    
    
    


# In[83]:


# Upload widget

upload_widget = widgets.FileUpload(
    accept=".txt,.docx,.pdf",
    multiple=False
)

output = widgets.Output()

def classify_resume(change):
    with output:
        clear_output()
        
        # Check the type of upload_widget.value
        if isinstance(upload_widget.value, dict):
            uploaded_file = list(upload_widget.value.values())[0]
            file_name = uploaded_file['metadata']['name']
            content = uploaded_file['content']
        elif isinstance(upload_widget.value, tuple) or isinstance(upload_widget.value, list):
            uploaded_file = upload_widget.value[0]
            file_name = uploaded_file['name']
            content = uploaded_file['content']
        else:
            print("Cannot read uploaded file!")
            return

        # Save uploaded file temporarily
        with open(file_name, "wb") as f:
            f.write(content)

        # Read resume text based on file type
        if file_name.endswith(".txt"):
            resume_text = read_txt(file_name)
        elif file_name.endswith(".docx"):
            resume_text = read_docx(file_name)
        elif file_name.endswith(".pdf"):
            resume_text = read_pdf(file_name)
        else:
            print("Unsupported file type!")
            return

        # Clean, transform and predict
        cleaned_resume = clean_resume(resume_text)
        input_features = tfidf.transform([cleaned_resume])
        prediction_id = clf.predict(input_features)[0]
        category_name = category_mapping.get(prediction_id, "Unknown")

        print(f"Predicted Category: {category_name}")
        
# Connect upload widget to classifier
upload_widget.observe(classify_resume, names='value')
display(widgets.VBox([upload_widget, output]))
        

