"""The numbers, the texts and the figures of v2's documents (v2-s7-m2, m3).

The texts are the final report, the design document and the front page of the repository. No
number in them is typed by hand (docs/v2/milestone_designs_v2.md §5.26, §5.27):

    configs/v2/final_report.yaml          every number once: the cell of a committed table it
                                          is, or the formula over other numbers it comes from
    docs/v2/final_report_v2.source.md     the source of a text, here of the report; a number
                                          stands in it as {{its_key}}
        |
        |  scripts/v2_final_report.py text          (needs no matplotlib)
        v
    docs/v2/final_report_v2.numbers.csv   every number: its value, its source, where it is used
    docs/v2/final_report_v2.md            the text with the numbers filled in

        |  scripts/v2_final_report.py figures       (in .venv-tools, the one with matplotlib)
        v
    docs/v2/figures/*.png                 the figures, their numbers from the same table
    docs/v2/figures/figures.csv           which file was drawn, from which code
    docs/v2/figures/figure_inputs.csv     every number and word that a figure was drawn from

tests/unit/test_report_v2_files.py computes all of it again and fails when a source table, the
table of the numbers, a text, what was written from it, or a figure disagree.

The package runs on the laptop only. It reads committed files and writes the files above; it
loads neither polars, torch nor lightgbm, and matplotlib only while it draws.
"""
