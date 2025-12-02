import attrs
from typing import Dict
import pickle
import requests
import io
import pandas as pd
import geopandas as gpd
from pyproj import Transformer
import numpy as np
from scipy.interpolate import griddata
from datetime import datetime, timezone, timedelta
from pathlib import Path

current_dir = Path(__file__).resolve().parent


@attrs.define
class Station:
    # Třída pro data z ČHMI stanic.
    wsi: str   # identifikátor stanice
    name: str  # jméno stanice
    lon: float # zeměpisná délka
    lat: float # zeměpisná šířka
    fields: Dict[str,float] = attrs.field(factory=dict) # hodnoty jednotlivých měřených veličin
#     T: float   # teplota [°C]
#     F: float   # rychlost větru [m/s]
#     D: float   # směr větru [stupně]

class CHMI:
  # Třída pro získání měřených dat z ČHMI opendata webu.
  # Hlavní účel je shromáždit data z jednotlivých stanic
  # a vytvořit z nich "mapu" pro vymezenou oblast.

  def __init__(self, url="https://opendata.chmi.cz"):
    self.url = url
    
    self.now_utc = datetime.now(timezone.utc)
    self.date = self.now_utc.strftime("%Y%m%d")
    self.datetime = (self.now_utc - timedelta(hours=1,minutes=self.now_utc.minute%10, seconds=self.now_utc.second,microseconds=self.now_utc.microsecond)).strftime('%Y-%m-%dT%H:%M:00Z')

    self.cz = None # objekt pro kreslení hranice ČR - inicialicuje se v plot_czechia()



  def save(self, filename=current_dir/"chmi.pkl"):
    # Uložení instance do souboru - umožní opakované využití jednou stažených dat.
    with open(filename, "wb") as f:
      pickle.dump(self, f)


  @classmethod
  def load(self, filename=current_dir/"chmi.pkl", update=True):
    # Načtení objektu CHMI ze souboru. Využijí se tak již stažená data.
    # Pokud je nastaveno update=True, zkontroluje se, zda načtená data
    # jsou aktuální. Pokud ne, stáhnou se aktuální data.
    now_utc = datetime.now(timezone.utc)
    dt = (now_utc - timedelta(hours=1, minutes=now_utc.minute % 10, seconds=now_utc.second,
                              microseconds=now_utc.microsecond)).strftime('%Y-%m-%dT%H:%M:00Z')
    try:
      with open(filename, "rb") as f:
        obj = pickle.load(f)
        if obj.datetime != dt and update:
            raise Exception
        print(f"Načtena ČHMI opendata z {obj.datetime} (UTC)")
    except Exception:

      print(f"Stahuji ČHMI opendata z {dt} (UTC):")
      obj = CHMI()
      obj.get_stations()
      obj.get_fields()
    return obj


  def get_stations(self, lon_range=[12,19], lat_range=[48.5,51.5]):
    # Načtení metadat - polohy měřících stanic.
    print("Načítám meteorologické stanice...", end="", flush=True)
    url = f"{self.url}/meteorology/climate/now/metadata/meta1-{self.date}.json"
    r = requests.get(url)
    r.raise_for_status()
    df_loc = pd.read_json(io.StringIO(r.text))
    header = df_loc['data']['data']['header'].split(",")
    idx_wsi = header.index('WSI')
    idx_name = header.index('FULL_NAME')
    idx_lon = header.index('GEOGR1')
    idx_lat = header.index('GEOGR2')
    self.stations = []
    for loc in df_loc['data']['data']['values']:
      if lat_range[0] <= loc[idx_lat] <= lat_range[1] and lon_range[0] <= loc[idx_lon] <= lon_range[1]:
        self.stations.append( Station(wsi=loc[idx_wsi], name=loc[idx_name], lat=loc[idx_lat], lon=loc[idx_lon]) )
    self.save()
    print("hotovo.")


  def get_fields(self, fields=["T","D","F"]):
    # Načtení meteorologických dat.
    print("Načítám data ze stanic...", end="", flush=True)
    for station in self.stations:
        url = f"{self.url}/meteorology/climate/now/data/10m-{station.wsi}-{self.date}.json"
        r = requests.get(url)
        if r.ok:
          df = pd.read_json(io.StringIO(r.text))
          header = df['data']['data']['header'].split(",")
          values = df['data']['data']['values']
          idx_field = header.index('ELEMENT')
          idx_time = header.index('DT')
          idx_value = header.index('VAL')
          for data in values:
            if data[idx_field] in fields and data[idx_time] == self.datetime:
              station.fields[data[idx_field]] = np.nan if data[idx_value] == "" else float(data[idx_value])
    self.save()
    print("hotovo.")


  def field_map(self, field="T", lon_range=[12,19], lat_range=[48.5,51.5], N_lon=500, N_lat=333):
    # Vytvoření "mapy" pro dané pole a rozsah GPS souřadnic.
    # Data se interpolují do mřížky N_lon x N_lat bodů.

    points = []
    values = []
    for s in self.stations:
      if field in s.fields and not np.isnan(s.fields[field]):
        points.append([s.lon,s.lat])
        values.append(s.fields[field])

    # Transformace hranic z GPS do metrického systému
    transformer = Transformer.from_crs(4326, 3035, always_xy=True)
    lonb, latb = np.meshgrid(lon_range, lat_range)
    Xb, Yb = transformer.transform(lonb, latb)

    # Definice mřížky
    span_x = np.linspace(Xb.min(), Xb.max(), N_lon, endpoint=True)
    span_y = np.linspace(Yb.min(), Yb.max(), N_lat, endpoint=True)
    grid_x, grid_y = np.meshgrid(span_x, span_y, indexing='ij')

    # Transformace mřížky z metrického systému do GPS
    transformer = Transformer.from_crs(3035, 4326, always_xy=True)
    grid_lon, grid_lat = transformer.transform(grid_x, grid_y)

    # Interpolace
    grid_near = griddata(points, values, (grid_lon, grid_lat), method='nearest')
    grid_lin = griddata(points, values, (grid_lon, grid_lat), method='linear')
    grid = np.where(np.isnan(grid_lin), grid_near, grid_lin)

    df = {
        'x': grid_x,
        'y': grid_y,
        field: grid
    }
    return df

  def wind_field_map(self, size_field="F", angle_field="D", lon_range=[12, 19], lat_range=[48.5, 51.5], N_lon=500, N_lat=330):
      # Vytvoření větrné "mapy" pro danou oblast.
      # Data se interpolují do mřížky N_lon x N_lat bodů.

      df_size = self.field_map(size_field, lon_range=lon_range, lat_range=lat_range, N_lon=N_lon, N_lat=N_lat)
      df_angle = self.field_map(angle_field, lon_range=lon_range, lat_range=lat_range, N_lon=N_lon, N_lat=N_lat)
      angle = np.deg2rad(df_angle[angle_field])

      # Úhel je azimut směru, odkud vítr vane; (u,v) udávají směr, kam vane
      u = -df_size[size_field] * np.sin(angle)
      v = -df_size[size_field] * np.cos(angle)
      df_wind = {
          'x': df_size["x"],
          'y': df_size["y"],
          'u': u,
          'v': v
      }
      return df_wind

  def plot_czechia(self, ax):
      # Nakreslení hranice ČR

      if self.cz is None:
          # Soubor s mapami států
          fp = current_dir / "geopandas/ne_10m_admin_0_countries.shp"
          world = gpd.read_file(fp)
          self.cz = world[world['NAME'] == "Czechia"].to_crs(epsg=3035)

      return self.cz.boundary.plot(ax=ax, color='black')



if __name__ == "__main__":

    # Příklad použití - zobrazení mapy ČR s aktuální teplotou a větrem
    import matplotlib.pyplot as plt

    # Získání dat o teplotě a větru
    chmi = CHMI().load()
    df_temp = chmi.field_map("T")
    df_wind = chmi.wind_field_map(N_lon=50, N_lat=33)
    xmin, xmax, ymin, ymax = df_temp["x"].min(), df_temp["x"].max(), df_temp["y"].min(), df_temp["y"].max()

    # Nakreslení hranice ČR
    fig,ax = plt.subplots()
    chmi.plot_czechia(ax)

    # Teplotní mapa
    temp = ax.imshow(
        df_temp["T"].T,
        extent=[xmin, xmax, ymin, ymax],
        cmap="coolwarm",
        origin='lower'
    )
    cbar = plt.colorbar(temp, ax=ax)
    cbar.set_label("Teplota [°C]")

    # Pole rychlosti větru
    ax.quiver(df_wind["x"], df_wind["y"], df_wind['u'], df_wind['v'], angles='xy')

    # Nastavení škály v km
    ax.set_xticks(ax.get_xticks())  # zachová pozice ticků
    ax.set_yticks(ax.get_yticks())
    ax.set_xticklabels([f"{x / 1000:.0f}" for x in ax.get_xticks()])
    ax.set_yticklabels([f"{y / 1000:.0f}" for y in ax.get_yticks()])
    ax.set_xlabel("X [km]")
    ax.set_ylabel("Y [km]")

    # Titulek a zobrazení obrázku
    ax.set_title(f"Interpolovaná teplotní mapa ČR {chmi.datetime} (UTC)")
    ax.set_aspect('equal')
    plt.show()
