# Course data

One folder per course:

```
data/<course>/
  slides/*.pdf          lecture slides
  exams/*.pdf           past exam papers - put the year and term in the name
                        (2019_fall_final.pdf, 2020_spring_q1.pdf) so they sort chronologically
  exams/solutions/      optional, ignored by the agents
  syllabus.pdf|txt|md   optional but recommended: the topic map follows it
```

## Public demo dataset (MIT OpenCourseWare)

```
python scripts/download_ocw.py --quizzes
```

This downloads **MIT 6.003 Signals and Systems (Fall 2011)**: 25 lecture-slide PDFs, the
final exams from Fall 2009, Spring 2010 and Fall 2011, eight quizzes, and the syllabus.
It gives 11 dated papers, so the held-out priority test has 9 walk-forward folds.
The material is licensed CC BY-NC-SA 4.0 by MIT OpenCourseWare
(https://ocw.mit.edu/courses/6-003-signals-and-systems-fall-2011/).

## Offline sample

```
python scripts/make_sample_course.py
```

This writes a small synthetic course (`data/sample_signals`) that the tests and the offline demo use.

Keep your own course files private. `data/` is git-ignored.
