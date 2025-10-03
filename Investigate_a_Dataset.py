#!/usr/bin/env python
# coding: utf-8

# # Project: Investigate a Dataset - Medical Appointment No Shows
# 
# ## Table of Contents
# <ul>
# <li><a href="#intro">Introduction</a></li>
# <li><a href="#wrangling">Data Wrangling</a></li>
# <li><a href="#eda">Exploratory Data Analysis</a></li>
# <li><a href="#conclusions">Conclusions</a></li>
# </ul>

# <a id='intro'></a>
# ## Introduction
# 
# ### Dataset Description 
# 
# This database has a total of 110,527 entries with 14 variables all centered around medical appointments and information about the patient who the appointment is for. The variables listed aim to help understand why the patient did or did not miss their appointment. These variables include: 
# <ul>
#     <li><b>PatientID</b> - the patient's id number as it is listed in the medical facility's system</li>
#     <li><b>AppointmentID</b> - the appointment id number as listed in the medical facility's system</li>
#     <li><b>Gender</b></li>
#     <li><b>AppointmentDay</b> - the date of the appointment</li>
#     <li><b>ScheduledDay</b> - the time and day when the appointment was scheduled</li>
#     <li><b>Age</b> - the age of the patient</li>
#     <li><b>Neighborhood</b> - the location that the appointment will take place at</li>
#     <li><b>Scholarship</b> - if the patient receives financial assistance through <a href="https://en.wikipedia.org/wiki/Bolsa_Fam%C3%ADlia"> Bolsa Familia</a>)</li>
#     <li><b>Hypertension</b></li>
#     <li><b>Diabetes</b></li>
#     <li><b>Alcoholism</b></li>
#     <li><b>Handcap</b> - how many mobility aids the patient requires</li>
#     <li><b>SMS Received</b> - how many text message reminders the patient received</li>
#     <li><b>No-show</b> - if the patient missed their appointment</li>
# </ul>
# 
# 
# ### Question(s) for Analysis
# <ul>
#     <li>Does the time and date when the appointment was made have an effect on how likely the patient is to show?</li>
#     <li>Does the patient's age have any correlation to how likely they are to show to their appointment?</li>
#     <li>Are there any factors that stand out about the percentage of people who do not show to their appointments?</li>
#     </ul>

# In[1]:


import pandas as pd
import numpy as np
import datetime
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches


# <a id='wrangling'></a>
# ## Data Wrangling
# 
# 
# ### General Properties

# In[2]:


df_raw = pd.read_csv('./Database_No_show_appointments/noshowappointments-kagglev2-may-2016.csv')
df_raw.info()


# In[3]:


df_raw.head()


# In[4]:


df_raw.nunique()


# Using info() and nunique() I am already able to see that there are a lot of optimizations that should be done on this data to make it easier to work with. Namely with ScheduledDay, which could be simplified by removing seconds or even rounding the time to the nearest half hour.
# 
# It might be worth it to split the ScheduledDay column into DateScheduled and TimeScheduled.
# 
# AppointmentID is not very useful to us as all entries are unique and unrelated to any other variable, therefore this column should be dropped in order to cut down on file size. PatientID would be better to work with if it was a number out of 62299 (total unique patient ids) rather than a float that gets cut off in most visualizations, but this might be an unnecessary change to make for our purposes.
# 
# The variables Gender, Scholarship, Hipertension, Diabetes, Alcoholism, Handcap, SMS_received and No-show can all be converted to datatype category to save a ton of space.
# 
# Interestingly, there are more appointment ids than patient ids meaning that we have multiple appointments for the same patient present in the database. It will be interesting to see if there is a correlation there ie. patient missed their original appointment and had to make a new one.

# 
# ### Data Cleaning
#  

# In[5]:


df = df_raw.drop(columns=['AppointmentID'])
df["Gender"] = df["Gender"].astype("category")
df["Scholarship"] = df["Scholarship"].astype("category")
df["Hipertension"] = df["Hipertension"].astype("category")
df["Diabetes"] = df["Diabetes"].astype("category")
df["Alcoholism"] = df["Alcoholism"].astype("category")
df["Handcap"] = df["Handcap"].astype("category")
df["SMS_received"] = df["SMS_received"].astype("category")
df["No-show"] = df["No-show"].astype("category")
df.info()


# Already we have gone from a database of file size 11.8+ MB to a file size of 5.1+ MB.
# 
# Next, the columns ScheduledDay and AppointmentDay should both be turned into datatype datetime for better analysis.

# In[6]:


df["ScheduledDay"] = pd.to_datetime(df["ScheduledDay"])
df["AppointmentDay"] = pd.to_datetime(df["AppointmentDay"])


# Now that both date variables have been converted, we can use the functions available for the datetime datatype like asking what the date was without any timezone information. I believe this will be useful as I have already seen that the first entries are of appointments that were made on the same day as they were scheduled.

# At the moment I cannot use df.query('No-show == "Yes"') because of a syntax error. I will resolve this by renaming the column to No_show.

# In[7]:


df.rename(columns={"No-show": "No_show"}, inplace=True)
df_noshow = df.query('No_show == "Yes"')
df_noshow.head()


# Now, I can also make a "Showed" subset of all the patients who showed up to their appointments.

# In[8]:


df_showed = df.query('No_show == "No"')
df_showed.head()


# After some analysis, I think it would be best to add a field called Waittime to measure the gap between the day of scheduling the appointment and the day of the appointment. There seem to be a good number of appointments made on the same day as they are scheduled as shown below.

# In[9]:


print("Appointment scheduled on", df["ScheduledDay"][0].date(), "for", df["AppointmentDay"][0].date())


# Creating a new column with extrapolated data:

# In[10]:


df['Waittime'] = (df['AppointmentDay'] - df['ScheduledDay']).dt.days


# Unfortunately, this has brought up an error due to the AppointmentDay missing a timestamp and the ScheduledDay having one. 

# In[11]:


df_oob = df.query('Waittime < 0')
df_oob['Waittime'].value_counts()


# We can understand this as the instances of Waittime being -1 are for when the appointment was made the same day as it took place. The instances where Waittime is even lower are most likely data input errors, which I can now target and remove.

# In[12]:


df.loc[df['Waittime'] < -1] = np.nan
df.dropna()


# In[13]:


#checking that null values were cleared correctly
df_sameday = df.query('Waittime < 0')
df_sameday['Waittime'].value_counts()


# Adding the day of the week that the appointment was set for to another column for future analysis.

# In[14]:


df['DayofWeek'] = df['AppointmentDay'].dt.dayofweek
df['DayofWeek'].value_counts()


# Adding the hour the appointment was scheduled at to another column; again for future analysis.

# In[15]:


df['SchedHour'] = df['ScheduledDay'].dt.hour
df['SchedHour'].describe()


# Using the mean of SchedHour we can see that the average appointment is made just after 10:45 in the morning.

# <a id='eda'></a>
# ## Exploratory Data Analysis

# Now that the data is clean and additional columns have been added that contain more relevant information, it is possible to start with visualizations.

# In[16]:


def pie_chart(dataset, vtitle):
    dataset['No_show'].value_counts().plot(kind='pie',figsize=(4,4), ylabel="No Show", title=vtitle);


# ### ScheduledDay vs AppointmentDay vs No-show

# Already, we can see that show rates are overwhelmingly good for appointments made day-of.

# In[17]:


pie_chart(df_sameday, 'Same Day')


# Now we can get the percentage of no-shows for appointments made in advance.

# In[18]:


df_sched = df.query('Waittime > 0')
pie_chart(df_sched, 'Scheduled In Advance')


# As I am now confident that these are a reflection of walk-in appointments, I will be working with appointments scheduled in advance from here on.

# ### Age Group versus No-show

# In[19]:


for group in df_sched['No_show'].unique():
    # Filter the dataset by show or no-show and add both to a histogram
    filtered_df = df_sched[df_sched['No_show']==group]
    filtered_df['Age'].hist(bins=30, figsize=(8, 8))
    
plt.xlabel('Patient Age')
plt.ylabel('Total Appointments')
orange_patch = mpatches.Patch(color='orange', label='No show')
blue_patch = mpatches.Patch(color='blue', label='Show')
plt.legend(handles=[blue_patch, orange_patch])
plt.show()


# Using this histogram, I can see that there is definitely a variation that goes alongside how old the patient is. To investigate this further, I will create new dataframes broken up by the age group the patient falls under.

# In[20]:


#young children
df_y = df_sched.query('Age < 5')
#children
df_c = df_sched.query('Age >= 5 and Age < 12')
#young adults
df_ya = df_sched.query('Age >= 12 and Age < 24')
#adults
df_a = df_sched.query('Age >= 24 and Age < 65')
#retirement-age adults
df_ra = df_sched.query('Age >= 65')


# In[21]:


pie_chart(df_y, 'Young Children')


# In[22]:


pie_chart(df_c, 'Children')


# In[23]:


pie_chart(df_ya, 'Young Adults')


# In[24]:


pie_chart(df_a,'Adults')


# In[25]:


pie_chart(df_ra,'Retirement-age Adults')


# After seeing this spread of data it is easy to see that the young adult age group has the worst rate of showing to their appointments. This may be due to the impact of multiple different factors that are not included in the dataset. Factors like being enrolled in grade school or higher levels of education, living on or off of school campus, participation in extra-curricular activites, or whether or not the appointment was made by the patient themselves or a proxy, such as a parent.

# ### Time and Day vs No-show

# In[26]:


df_sched.groupby(["DayofWeek", "No_show"]).describe()


# Using groupby and specifying DayofWeek along with No_show. There is only a slightly better chance of the patient showing to their appointment if it is on a Tuesday (29%), Wednesday (around 28%) or a Thursday (around 28%). Mondays and Fridays both have a 30% chance of a no show.

# In[27]:


names = ['Monday', 'Tuesday', 'Wednesday', 'Thursday', 'Friday', 'Saturday']
for group in df_sched['No_show'].unique():
    # Filter the dataset by show or no-show and add both to a histogram
    filtered_df = df_sched[df_sched['No_show']==group]
    filtered_df['DayofWeek'].hist(bins=6, figsize=(8, 8))

plt.xlabel('Day of Week')
plt.ylabel('Total Appointments')
orange_patch = mpatches.Patch(color='orange', label='No show')
blue_patch = mpatches.Patch(color='blue', label='Show')
plt.legend(handles=[blue_patch, orange_patch])
plt.show()


# In[28]:


for group in df_sched['No_show'].unique():
    # Filter the dataset by show or no-show and add both to a histogram
    filtered_df = df_sched[df_sched['No_show']==group]
    filtered_df['SchedHour'].hist(bins=12, figsize=(8, 8))
    
plt.xlabel('Hour of Scheduling')
plt.ylabel('Total Appointments')
orange_patch = mpatches.Patch(color='orange', label='No show')
blue_patch = mpatches.Patch(color='blue', label='Show')
plt.legend(handles=[blue_patch, orange_patch])
plt.show()


# Using this multi-variable histogram, we can see that there is clearly a better rate of patients showing to their appointments if the appointment was made in the early morning or around noon. Overall, it appears that there is a better rate of patients showing if their appointments were made in the morning rather than the afternoon.

# <a id='conclusions'></a>
# ## Conclusions
# 
# Through this investigation, I have found several correlations between patients and how likely they are to show to their appointments. Correlations such as the patient falling into the young-adult category or the appointment being made in the afternoon rather than the morning. However, I cannot confidently say that these factors are in fact the cause of these patients missing their appointments. There are too many other factors that this dataset is missing that would give better insight into why the patient may have missed their appointment. 
# 
# One variable that I would have liked to see included in this dataset is whether or not the appointment was made by the patient themselves or by someone else. Being responsible for making your own appointments would make sense, to me, to help with remembering that you have somewhere to be at that time. The same way that writing your notes instead of typing them seems to result in being able to better recall them later. But, since this variable was not included, I cannot make any assessments about it.
# 
# Additionally, although I segmented out the appointments that appeared to be walk-ins, it would have been great to see a variable included containing whether or not it was to be a standard appointment or something else like a consultation. 

# In[29]:


# Running this cell will execute a bash command to convert this notebook to an .html file
get_ipython().system('python -m nbconvert --to html Investigate_a_Dataset.ipynb')

