# super-duper-fiesta
import numpy as np
import pandas as pd
import geopandas as gpd
from shapely.geometry import Point
import osmnx as ox

# ==========================================
# 1. ИСХОДНЫЕ ДАННЫЕ ПО РАЙОНАМ ТАРАЗА
# Координаты привязаны к жилым центрам массивов, а не к крышам школ
# ==========================================
DISTRICTS_DATA = [
    # name, lat, lon, pop_k, child_share, is_periphery
    ("Шолдала*", 42.8455, 71.2980, 15.0, 0.36, True),
    ("Кумшагал*", 42.8620, 71.3350, 12.0, 0.35, True),
    ("Сахпоселок*", 42.9210, 71.4350, 12.0, 0.33, True),
    ("Байтерек (13 мкр)", 42.8850, 71.3320, 22.0, 0.38, True),
    ("Улы Дала (15 мкр)", 42.8805, 71.3210, 28.0, 0.40, True),
    ("Карасу (5 мкр)", 42.8935, 71.3520, 18.0, 0.31, False),
    ("Солнечный", 42.8840, 71.3440, 18.0, 0.32, False),
    ("Центр-Север (Пушкина)", 42.9080, 71.3850, 15.0, 0.28, False),
    ("Акбулак (1 мкр)", 42.8975, 71.3680, 18.0, 0.30, False),
    ("Центр", 42.9000, 71.3770, 25.0, 0.27, False),
    ("Салтанат (4 мкр)", 42.8955, 71.3590, 20.0, 0.31, False),
    ("Астана (12 мкр)", 42.8910, 71.3450, 25.0, 0.34, False),
    ("Талас (3 мкр)", 42.8920, 71.3630, 18.0, 0.30, False),
    ("Жайлау (6 мкр)", 42.8890, 71.3560, 20.0, 0.31, False),
    ("Самал (7 мкр)", 42.8870, 71.3610, 22.0, 0.32, False),
]

# База ключевых школ Тараза (замените/дополните из файла data/schools_taraz.csv)
# tier: 'top' (НИШ, БИЛ, Дарын), 'strong' (гимназии/лицеи), 'regular' (обычные)
# capacity: проектная мощность (учеников)
SCHOOLS_DATA = [
    ("НИШ ФМН Тараз", 42.8825, 71.3265, "top", 720),
    ("БИЛ (КТЛ) Тараз", 42.9045, 71.3810, "top", 600),
    ("Школа-интернат Дарын", 42.8990, 71.3740, "top", 500),
    ("Гимназия №40", 42.8985, 71.3795, "strong", 1200),
    ("Гимназия №8", 42.9015, 71.3720, "strong", 1100),
    ("Школа-гимназия №24", 42.8930, 71.3540, "strong", 1300),
    ("Школа №55 (Шолдала)", 42.8430, 71.2950, "regular", 900),
    ("Школа №56 (Кумшагал)", 42.8605, 71.3310, "regular", 850),
    ("Школа №70", 42.8510, 71.3100, "regular", 1000),
    ("Школа №23 (Сахпоселок)", 42.9195, 71.4320, "regular", 950),
    ("Школа №18", 42.9060, 71.3910, "regular", 1000),
]

# ==========================================
# 2. АВТОМАТИЧЕСКАЯ ПОДГРУЗКА КРУЖКОВ И БИБЛИОТЕК ИЗ OSM
# ==========================================
def fetch_osm_amenities(place_name="Taraz, Kazakhstan"):
    """Загружает библиотеки и центры доп. образования из OpenStreetMap."""
    try:
        tags = {"amenity": ["library", "community_centre", "arts_centre", "music_school"]}
        gdf = ox.features_from_place(place_name, tags=tags)
        gdf = gdf.to_crs(epsg=32642)  # UTM zone 42N для точных метров в Таразе
        gdf["centroid"] = gdf.geometry.centroid
        gdf_wgs = gdf.set_geometry("centroid").to_crs(epsg=4326)
        amenities = pd.DataFrame({
            "name": gdf_wgs.get("name", "Центр/Библиотека").fillna("Объект доп. образования"),
            "lat": gdf_wgs.geometry.y,
            "lon": gdf_wgs.geometry.x,
            "type": gdf_wgs["amenity"]
        })
        return amenities
    except Exception as e:
        print(f"OSM недоступен ({e}), используем резервные точки.")
        return pd.DataFrame([
            ("Областная библиотека им. Ш. Уалиханова", 42.9005, 71.3760, "library"),
            ("Дворец школьников", 42.8960, 71.3650, "arts_centre"),
        ])

# ==========================================
# 3. РАСЧЁТ ВРЕМЕНИ В ПУТИ (ИСПРАВЛЕННАЯ МОДЕЛЬ)
# ==========================================
def haversine_km(lat1, lon1, lat2, lon2):
    """Расстояние по прямой с поправочным коэффициентом уличной сети (1.28)."""
    R = 6371.0
    phi1, phi2 = np.radians(lat1), np.radians(lat2)
    dphi = np.radians(lat2 - lat1)
    dlambda = np.radians(lon2 - lon1)
    a = np.sin(dphi / 2.0)**2 + np.cos(phi1) * np.cos(phi2) * np.sin(dlambda / 2.0)**2
    dist_straight = 2 * R * np.arctan2(np.sqrt(a), np.sqrt(1 - a))
    return dist_straight * 1.28  # Коэффициент извилистости дорог

def travel_time_minutes(dist_km, walk_threshold_km, bus_speed_kmh, is_periphery):
    """
    Исправленный расчёт времени:
    - Если расстояние <= пешего порога: идём пешком (4.5 км/ч).
    - Иначе: подход к остановке (4 мин) + ожидание (половина интервала) + поездка на автобусе.
    """
    walk_speed_kmh = 4.5
    if dist_km <= walk_threshold_km:
        return (dist_km / walk_speed_kmh) * 60.0
    
    # На окраинах интервал 20 мин (ожидание 10 мин), в центре 10 мин (ожидание 5 мин)
    wait_time = 10.0 if is_periphery else 5.0
    access_walk_time = 4.0  # подход к остановке и от остановки
    ride_time = (dist_km / bus_speed_kmh) * 60.0
    return access_walk_time + wait_time + ride_time

# ==========================================
# 4. МЕТОД 2SFCA И ИНДЕКС ДЖИНИ С УЧЁТОМ ВМЕСТИМОСТИ ШКОЛ
# ==========================================
def gaussian_weight(time_min, max_time=30.0):
    """Гауссово затухание доступности по времени."""
    if time_min > max_time:
        return 0.0
    return np.exp(-0.5 * (time_min / (max_time / 2.5))**2)

def compute_2sfca_and_gini(districts_df, schools_df, walk_thresh, bus_speed, max_time=30.0):
    """Двухшаговый метод плавающей области охвата (2SFCA) с весом качества и мощности."""
    tier_weights = {"top": 1.5, "strong": 1.2, "regular": 0.7}
    
    # Шаг 1: Для каждой школы j считаем отношение (взвешенная мощность / спрос детей в зоне охвата)
    R_j = []
    for _, sch in schools_df.iterrows():
        effective_capacity = sch["capacity"] * tier_weights[sch["tier"]]
        demand_sum = 0.0
        for _, dist in districts_df.iterrows():
            d_km = haversine_km(dist["lat"], dist["lon"], sch["lat"], sch["lon"])
            t_min = travel_time_minutes(d_km, walk_thresh, bus_speed, dist["is_periphery"])
            w = gaussian_weight(t_min, max_time)
            demand_sum += dist["children"] * w
        R_j.append(effective_capacity / demand_sum if demand_sum > 0 else 0.0)
    schools_df["R_j"] = R_j

    # Шаг 2: Для каждого района i суммируем доступность R_j всех школ в радиусе max_time
    A_i = []
    for _, dist in districts_df.iterrows():
        access_score = 0.0
        for _, sch in schools_df.iterrows():
            d_km = haversine_km(dist["lat"], dist["lon"], sch["lat"], sch["lon"])
            t_min = travel_time_minutes(d_km, walk_thresh, bus_speed, dist["is_periphery"])
            w = gaussian_weight(t_min, max_time)
            access_score += sch["R_j"] * w
        A_i.append(access_score)
    
    # Расчёт взвешенного по числу детей коэффициента Джини
    a = np.array(A_i)
    w = districts_df["children"].values
    sorted_idx = np.argsort(a)
    a = a[sorted_idx]
    w = w[sorted_idx]
    cum_w = np.cumsum(w) / np.sum(w)
    cum_aw = np.cumsum(a * w) / np.sum(a * w)
    gini = 1.0 - np.sum((cum_aw[1:] + cum_aw[:-1]) * (cum_w[1:] - cum_w[:-1]))
    return A_i, gini

# ==========================================
# 5. ЗАПУСК ВСЕХ 7 СЦЕНАРИЕВ (SENSITIVITY ANALYSIS)
# ==========================================
def run_pipeline():
    districts = pd.DataFrame(
        DISTRICTS_DATA,
        columns=["district", "lat", "lon", "pop_k", "child_share", "is_periphery"]
    )
    districts["children"] = districts["pop_k"] * 1000 * districts["child_share"]
    
    schools = pd.DataFrame(
        SCHOOLS_DATA,
        columns=["name", "lat", "lon", "tier", "capacity"]
    )
    amenities = fetch_osm_amenities()

    # Сценарии: (код, название, пеший_порог_км, скорость_автобуса_кмч, вес_школ, вес_кружков)
    scenarios = [
        ("Base", "Базовый", 0.8, 18.0, 0.80, 0.20),
        ("S1", "Строгий пеший порог (500 м)", 0.5, 18.0, 0.80, 0.20),
        ("S2", "Расширенный порог (1200 м)", 1.2, 18.0, 0.80, 0.20),
        ("S3", "Час пик (14 км/ч)", 0.8, 14.0, 0.80, 0.20),
        ("S4", "Свободные дороги (24 км/ч)", 0.8, 24.0, 0.80, 0.20),
        ("S5", "Акцент на школы", 0.8, 18.0, 0.95, 0.05),
        ("S6", "Акцент на кружки/библиотеки", 0.8, 18.0, 0.60, 0.40),
    ]

    strong_schools = schools[schools["tier"].isin(["top", "strong"])]
    sensitivity_results = []

    for code, label, walk_km, speed, w_sch, w_am in scenarios:
        idx_list = []
        any_sch_list = []
        for _, d in districts.iterrows():
            # Время до ближайшей сильной школы
            t_strong = min(
                travel_time_minutes(haversine_km(d["lat"], d["lon"], s["lat"], s["lon"]), walk_km, speed, d["is_periphery"])
                for _, s in strong_schools.iterrows()
            )
            # Время до любой школы
            t_any = min(
                travel_time_minutes(haversine_km(d["lat"], d["lon"], s["lat"], s["lon"]), walk_km, speed, d["is_periphery"])
                for _, s in schools.iterrows()
            )
            # Время до ближайшего кружка/библиотеки
            t_am = min(
                travel_time_minutes(haversine_km(d["lat"], d["lon"], a["lat"], a["lon"]), walk_km, speed, d["is_periphery"])
                for _, a in amenities.iterrows()
            )
            composite_index = w_sch * t_strong + w_am * t_am
            idx_list.append(composite_index)
            any_sch_list.append(t_any)

        temp = districts.copy()
        temp["index_min"] = idx_list
        temp["any_school_min"] = any_sch_list

        c_mean = np.average(temp[~temp["is_periphery"]]["index_min"], weights=temp[~temp["is_periphery"]]["children"])
        p_mean = np.average(temp[temp["is_periphery"]]["index_min"], weights=temp[temp["is_periphery"]]["children"])
        _, gini = compute_2sfca_and_gini(temp, schools.copy(), walk_km, speed)

        sensitivity_results.append({
            "code": code,
            "scenario": label,
            "center_min": round(c_mean, 1),
            "periphery_min": round(p_mean, 1),
            "ratio": round(p_mean / c_mean, 2),
            "gini_2sfca": round(gini, 3)
        })

        if code == "Base":
            base_df = temp.copy()

