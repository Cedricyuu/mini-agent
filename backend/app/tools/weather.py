"""One-day Open-Meteo forecasts, using the destination's local calendar."""

from datetime import date, timedelta
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

import httpx
from pydantic import BaseModel, Field, FiniteFloat

from app.tools.base import Tool, ToolArgs, ToolContext, ToolError

_GEOCODE = "https://geocoding-api.open-meteo.com/v1/search"
_FORECAST = "https://api.open-meteo.com/v1/forecast"
_DAILY = "weather_code,temperature_2m_min,temperature_2m_max,rain_sum,showers_sum"
_OFFSETS = {"今天": 0, "today": 0, "明天": 1, "tomorrow": 1, "后天": 2}
_CONDITIONS = {
    0: "晴", 1: "大部晴朗", 2: "多云", 3: "阴", 45: "雾", 48: "雾凇",
    51: "轻微毛毛雨", 53: "毛毛雨", 55: "浓密毛毛雨", 56: "轻微冻毛毛雨", 57: "冻毛毛雨",
    61: "小雨", 63: "中雨", 65: "大雨", 66: "小冻雨", 67: "大冻雨",
    71: "小雪", 73: "中雪", 75: "大雪", 77: "雪粒", 80: "小阵雨",
    81: "中阵雨", 82: "强阵雨", 85: "小阵雪", 86: "大阵雪",
    95: "雷暴", 96: "雷暴伴小冰雹", 97: "强雷暴", 99: "雷暴伴大冰雹",
}


class WeatherArgs(ToolArgs):
    city: str = Field(min_length=2, max_length=100, description="城市名，重名时可用“城市, 省或国家”")
    date: str = Field(min_length=1, max_length=10, description="当地今天、明天、后天或 YYYY-MM-DD")


class _Place(BaseModel):
    name: str = Field(min_length=1)
    latitude: float = Field(ge=-90, le=90)
    longitude: float = Field(ge=-180, le=180)
    timezone: str
    country: str = ""
    admin1: str = ""
    feature_code: str = ""
    population: int = 0


class _Day(BaseModel):
    weather_code: int
    temperature_2m_min: FiniteFloat
    temperature_2m_max: FiniteFloat
    rain_sum: FiniteFloat = Field(ge=0)
    showers_sum: FiniteFloat = Field(ge=0)


def _select_place(data: dict) -> _Place:
    places = [_Place.model_validate(p, strict=True) for p in data.get("results", [])]
    if not places:
        raise ToolError("CITY_NOT_FOUND", "未找到城市，请提供城市名或英文拼写。")
    # 北京、上海等城市的搜索结果还包含同名村庄。
    cities = [
        p for p in places
        if p.feature_code in {"PPLC", "PPLA", "PPLA2"} or p.population >= 100_000
    ] or places
    if len(cities) > 1:
        choices = "、".join(f"{p.name}（{p.country} {p.admin1}）" for p in cities[:3])
        raise ToolError("AMBIGUOUS_CITY", f"找到多个地点，请确认所在省或国家。候选有{choices}。")
    return cities[0]


def _target_date(value: str, today: date) -> str:
    offset = _OFFSETS.get(value.lower())
    if offset is not None:
        return (today + timedelta(days=offset)).isoformat()
    try:
        target = date.fromisoformat(value)
        if target.isoformat() != value:
            raise ValueError
    except ValueError:
        raise ToolError("INVALID_DATE", "请使用今天、明天、后天或 YYYY-MM-DD 日期。") from None
    if not 0 <= (target - today).days < 10:
        raise ToolError("DATE_OUT_OF_RANGE", "仅支持查询当地今天起 10 天内的天气。")
    return value


class WeatherTool(Tool[WeatherArgs]):
    name = "weather"
    description = "查询指定城市当地今天起 10 天内某一天的天气、气温和降雨预报。"
    args_model = WeatherArgs

    def __init__(self, client: httpx.AsyncClient) -> None:
        self.client = client

    async def _get(self, url: str, **params) -> dict:
        response = await self.client.get(url, params=params)
        response.raise_for_status()
        data = response.json()
        if not isinstance(data, dict) or data.get("error"):
            raise ValueError
        return data

    async def execute(self, args: WeatherArgs, context: ToolContext) -> dict:
        city, sep, area = args.city.replace("，", ",").partition(",")
        if len(city) > 2:
            city = city.removesuffix("市")
        try:
            geo = await self._get(_GEOCODE, name=city + sep + area, language="zh", count=5)
            place = _select_place(geo)
            today = context.now.astimezone(ZoneInfo(place.timezone)).date()
            target = _target_date(args.date, today)
            forecast = await self._get(
                _FORECAST,
                latitude=place.latitude,
                longitude=place.longitude,
                timezone=place.timezone,
                start_date=target,
                end_date=target,
                daily=_DAILY,
            )
            daily = forecast["daily"]
            if daily["time"] != [target]:
                raise ValueError
            day = _Day.model_validate(
                {key: daily[key][0] for key in _Day.model_fields}, strict=True
            )
            if day.temperature_2m_min > day.temperature_2m_max:
                raise ValueError
            condition = _CONDITIONS[day.weather_code]
        except httpx.TimeoutException:
            raise ToolError("WEATHER_TIMEOUT", "查询天气超时，请稍后再试。") from None
        except httpx.HTTPError:
            raise ToolError("WEATHER_UNAVAILABLE", "天气服务暂时不可用，请稍后再试。") from None
        except (ValueError, KeyError, TypeError, IndexError, ZoneInfoNotFoundError):
            raise ToolError("WEATHER_INVALID_DATA", "天气服务返回的数据缺失或无效。") from None

        rain = day.rain_sum + day.showers_sum
        return {
            "source": "Open-Meteo",
            "city": place.name,
            "timezone": place.timezone,
            "date": target,
            "condition": condition,
            "temp_min_c": day.temperature_2m_min,
            "temp_max_c": day.temperature_2m_max,
            "rain_mm": round(rain, 2),
            "has_rain": rain > 0 or 51 <= day.weather_code <= 67 or 80 <= day.weather_code <= 82,
        }
