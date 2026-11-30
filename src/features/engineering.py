"""The input columns and the 13 extra features made from them."""
import numpy as np
import pandas as pd

# The inputs known when the booking is made. Left out because they are only known later (leakage):
# ReservationStatus, ReservationStatusDate, IsCanceled, AssignedRoomType, BookingChanges,
# DaysInWaitingList, RequiredCarParkingSpaces, TotalOfSpecialRequests.
NUMERIC = ["LeadTime", "ArrivalDateYear", "ArrivalDateWeekNumber", "ArrivalDateDayOfMonth",
           "StaysInWeekendNights", "StaysInWeekNights", "Adults", "Children", "Babies",
           "IsRepeatedGuest", "PreviousCancellations", "PreviousBookingsNotCanceled"]
EXTRA = ["LogLeadTime", "TotalNights", "WeekendShare", "TotalGuests", "HasChildren", "HasCompany",
         "month_sin", "month_cos", "dow_sin", "dow_cos", "week_sin", "week_cos", "TimeIndex"]  # made by add_features()
CATEGORICAL = ["ArrivalDateMonth", "Meal", "Country", "MarketSegment", "DistributionChannel",
               "ReservedRoomType", "DepositType", "Agent", "CustomerType"]
INPUTS = NUMERIC + CATEGORICAL + ["Company"]  # Company is only used to make HasCompany


def add_features(df):
    """The 13 extra columns. Each row is computed on its own and nothing is learned, so there is no leakage."""
    df = df.copy()
    date = pd.to_datetime(df.ArrivalDateYear.astype(str) + "-" + df.ArrivalDateMonth + "-"
                          + df.ArrivalDateDayOfMonth.astype(str), format="%Y-%B-%d")
    nights = df.StaysInWeekendNights + df.StaysInWeekNights
    df["Children"] = df.Children.fillna(0)
    df["LogLeadTime"] = np.log1p(df.LeadTime)
    df["TotalNights"] = nights
    df["WeekendShare"] = df.StaysInWeekendNights / nights.replace(0, np.nan)  # 0 nights: empty, the median fills it
    df["TotalGuests"] = df.Adults + df.Children + df.Babies
    df["HasChildren"] = (df.Children + df.Babies > 0).astype(int)
    df["HasCompany"] = (pd.to_numeric(df.Company, errors="coerce") > 0).astype(int)  # "NULL" = no company
    df["Agent"] = pd.to_numeric(df.Agent, errors="coerce").fillna(-1).astype(int).astype(str)  # an ID, not an amount
    # sin/cos turn a cycle into a circle, so December sits next to January.
    for name, value, period in [("month", date.dt.month, 12), ("dow", date.dt.dayofweek, 7),
                                ("week", date.dt.isocalendar().week, 53)]:
        angle = 2 * np.pi * value.astype(float) / period
        df[name + "_sin"], df[name + "_cos"] = np.sin(angle), np.cos(angle)
    df["TimeIndex"] = (date - pd.Timestamp("2015-07-01")).dt.days / 30.4375  # months since the first arrival date: prices rise over time
    return df
