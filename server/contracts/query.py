"""Typed HTTP filters. Domain functions recheck business constraints for tools and scripts."""

from typing import Literal

from pydantic import Field

from . import Input, Level, ProductName


class Version(Input):
    expected_version: str | None = Field(None, min_length=1, max_length=128)


class Page(Input):
    offset: int = Field(0, ge=0)
    limit: int = Field(100, ge=1, le=500)


class Availability(Version):
    date: str
    product: ProductName | None = None
    head: int | None = Field(None, ge=0, le=23)


class Window(Version):
    start: str
    end: str


class Filter(Window):
    line_id: str | None = None
    cell_id: int | None = Field(None, ge=0, lt=4615)
    polarity: Literal["all", "positive", "negative", "zero"] = "all"
    min_abs_ka: float | None = Field(None, ge=0)
    max_abs_ka: float | None = Field(None, ge=0)


class Observations(Filter):
    points: int = Field(0, ge=0, le=1)


class Events(Filter, Page):
    pass


class Weather(Window, Page):
    cell_id: int = Field(ge=0, lt=4615)


class Time(Version):
    time: str
    product: ProductName


class Forecast(Time):
    head: int = Field(ge=0, le=23)


class Frame(Forecast):
    points: int = Field(0, ge=0, le=1)


class Leads(Time):
    cell_id: int | None = Field(None, ge=0, lt=4615)
    line_id: str | None = None


class Verification(Forecast):
    threshold: float | None = Field(None, ge=0, le=1)


class Grid(Verification, Leads):
    top_n: int = Field(10, ge=1, le=100)


class Lines(Forecast):
    line_id: str | None = None


class Trend(Window):
    product: ProductName
    head: int = Field(ge=0, le=23)


class Measures(Version):
    query: str | None = Field(None, max_length=4000)
    line_id: str | None = None
    risk_level: Level | None = None
    top_k: int = Field(5, ge=1, le=18)


class Metrics(Version):
    product: ProductName
    head: int | None = Field(None, ge=0, le=23)
    split: Literal["train", "val", "test"] | None = None


class Experiments(Version):
    product: ProductName | None = None
