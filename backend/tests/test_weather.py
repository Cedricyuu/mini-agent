import asyncio
from datetime import UTC, datetime

import httpx
import pytest

from app.tools.base import ToolContext, ToolError
from app.tools.weather import WeatherArgs, WeatherTool


# Local midnight has passed in Beijing but not in Los Angeles.
CONTEXT = ToolContext("alice", "window-1", "req", now=datetime(2026, 9, 1, 17, tzinfo=UTC))
BEIJING = {
    "name": "北京", "latitude": 39.9, "longitude": 116.4,
    "timezone": "Asia/Shanghai", "feature_code": "PPLC",
}


def query(*, city="北京", date="明天", places=(BEIJING,), daily=None, requests=None):
    def respond(request):
        if requests is not None:
            requests.append(request)
        if request.url.host == "geocoding-api.open-meteo.com":
            assert request.url.path == "/v1/search"
            assert request.url.params["language"] == "zh"
            return httpx.Response(200, json={"results": places})
        assert request.url.host == "api.open-meteo.com"
        assert request.url.path == "/v1/forecast"
        params = request.url.params
        assert params["start_date"] == params["end_date"]
        if isinstance(daily, Exception):
            raise daily
        if isinstance(daily, httpx.Response):
            return daily
        data = {
            "time": [params["start_date"]],
            "temperature_2m_min": [16.2],
            "temperature_2m_max": [26.5],
            "weather_code": [0],
            "rain_sum": [0],
            "showers_sum": [0],
        }
        assert set(params["daily"].split(",")) == data.keys() - {"time"}
        return httpx.Response(200, json={"daily": data | (daily or {})})

    async def run():
        async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as client:
            tool = WeatherTool(client)
            return await tool.execute(WeatherArgs(city=city, date=date), CONTEXT)

    return asyncio.run(run())


def test_chinese_city_and_destination_date_with_showers():
    requests = []
    result = query(
        city="北京市",
        places=[BEIJING | {"feature_code": "PPL", "latitude": 27.6}, BEIJING],
        daily={"weather_code": [81], "rain_sum": [0.1], "showers_sum": [0.2]},
        requests=requests,
    )
    geo, forecast = requests
    assert geo.url.params["name"] == "北京"
    assert forecast.url.params["latitude"] == "39.9"
    assert forecast.url.params["timezone"] == "Asia/Shanghai"
    assert result == {
        "city": "北京", "timezone": "Asia/Shanghai", "date": "2026-09-03",
        "condition": "中阵雨", "has_rain": True, "rain_mm": 0.3,
        "temp_min_c": 16.2, "temp_max_c": 26.5, "source": "Open-Meteo",
    }


@pytest.mark.parametrize(
    ("date", "expected"),
    [("today", "2026-09-01"), ("tomorrow", "2026-09-02"), ("后天", "2026-09-03"),
     ("2026-09-10", "2026-09-10")],
)
def test_sunny_weather_in_another_timezone(date, expected):
    west = BEIJING | {"name": "洛杉矶", "timezone": "America/Los_Angeles"}
    result = query(city="洛杉矶", date=date, places=[west])
    assert result["date"] == expected
    assert result["condition"] == "晴"
    assert not result["has_rain"]


@pytest.mark.parametrize(
    ("code", "showers", "rain"), [(2, 1.2, True), (71, 0, False), (61, 0, True)]
)
def test_showers_count_but_snow_alone_does_not(code, showers, rain):
    result = query(daily={"weather_code": [code], "showers_sum": [showers]})
    assert result["has_rain"] is rain


@pytest.mark.parametrize(
    ("params", "error"),
    [
        ({"places": []}, "CITY_NOT_FOUND"),
        ({"places": [BEIJING, BEIJING | {"admin1": "另一个省"}]}, "AMBIGUOUS_CITY"),
        ({"places": [BEIJING | {"timezone": "Not/AZone"}]}, "WEATHER_INVALID_DATA"),
        ({"date": "2026-02-29"}, "INVALID_DATE"),
        ({"date": "2026-09-01"}, "DATE_OUT_OF_RANGE"),
        ({"date": "2026-09-12"}, "DATE_OUT_OF_RANGE"),
    ],
)
def test_no_forecast_request_without_an_unambiguous_place_and_valid_date(params, error):
    requests = []
    with pytest.raises(ToolError) as caught:
        query(**params, requests=requests)
    assert caught.value.code == error
    assert len(requests) == 1


@pytest.mark.parametrize(
    ("daily", "error"),
    [
        (httpx.ReadTimeout("private"), "WEATHER_TIMEOUT"),
        (httpx.Response(503, text="private"), "WEATHER_UNAVAILABLE"),
        (httpx.Response(200, text="private"), "WEATHER_INVALID_DATA"),
        ({"temperature_2m_max": [None]}, "WEATHER_INVALID_DATA"),
        ({"rain_sum": [-1]}, "WEATHER_INVALID_DATA"),
        ({"showers_sum": []}, "WEATHER_INVALID_DATA"),
        ({"time": ["1999-01-01"]}, "WEATHER_INVALID_DATA"),
    ],
)
def test_failed_or_incomplete_forecasts_never_produce_fabricated_weather(daily, error):
    with pytest.raises(ToolError) as caught:
        query(daily=daily)
    assert caught.value.code == error
    assert "private" not in str(caught.value)
