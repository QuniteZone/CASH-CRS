{
  "ref": "dansbecker/exercise-basic-data-exploration",
  "title": "Exercise: Basic Data Exploration",
  "author": "DanB",
  "source": "# Set up code checking\nfrom learntools.core import binder\nbinder.bind(globals())\nfrom learntools.machine_learning.ex2 import *\nprint(\"Setup Complete\")\nimport pandas as pd\n\n# Path of the file to read\niowa_file_path = '../input/home-data-for-ml-course/train.csv'\n\n# Fill in the line below to read the file into a variable home_data\nhome_data = ____\n\n# Check your answer\nstep_1.check()\n# Lines below will give you a hint or solution code\n#step_1.hint()\n#step_1.solution()\n# Print summary statistics in next line\n____\n# What is the average lot size (rounded to nearest integer)?\navg_lot_size = ____\n\n# As of today, how old is the newest home (current year - the date in which it was built)\nnewest_home_age = ____\n\n# Check your answers\nstep_2.check()\n#step_2.hint()\n#step_2.solution()"
}