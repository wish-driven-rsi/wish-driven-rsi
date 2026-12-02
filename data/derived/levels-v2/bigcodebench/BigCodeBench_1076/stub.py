from datetime import datetime

import pandas as pd

try:
    from zoneinfo import ZoneInfo
except ImportError:
    from pytz import timezone as ZoneInfo

TIME_FORMAT = '%d/%m/%y %H:%M:%S.%f'

def task_func(time_strings, target_tz):
    # TODO: implement this function.
    pass
