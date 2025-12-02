import pandas as pd
import pvlib


def solar_irradiance(lat, lon, start, dt, Nt, tz='Europe/Prague', model='ineichen'):
    """
    Vypočítá sluneční osvit při bezmračné obloze (GHI, DNI, DHI) pro dané souřadnice lat/lon a časovou mřížku.
    Vrátí pandas.DataFrame indexovaný časovými značkami se sloupci:
      ['ghi','dni','dhi','zenith','azimuth','elevation'] (GHI je v W/m^2)
    Parametry
    - lat, lon : souřadnice v GPS (stupně)
    - start : str nebo pandas.Timestamp (YYYY-MM-DD HH:mm:ss)
    - dt: float (časový krok v hodinách)
    - Nt: int (počet časových kroků)
    - tz : timezone string (implicitně 'Europe/Prague')
    - model : jméno modelu clear-sky, podporovaného pvlib, např. 'ineichen' (výchozí)
    """
    # Vytvoření časové mřížky
    times = pd.date_range(
        start=pd.Timestamp(start, tz=tz),
        periods=Nt,
        freq=pd.Timedelta(hours=dt),
        inclusive='left'
    )

    # Vytvoření objektu pro lokaci
    loc = pvlib.location.Location(latitude=lat, longitude=lon, tz=tz)

    # solární pozice
    sp = loc.get_solarposition(times)
    # výška slunce nad obzorem
    sp['elevation'] = 90 - sp['zenith']

    # osvit při bezmračné obloze
    cs = loc.get_clearsky(times, model=model)  # vrací sloupce ghi, dni, dhi

    # spojení výsledků
    df = pd.concat([cs, sp[['zenith', 'azimuth', 'elevation']]], axis=1)

    return df



# ---------- Příklad použití ----------
if __name__ == "__main__":
    lat, lon = 50.0755, 14.4378  # Praha
    date = "2025-06-21"  # například letní slunovrat
    df = solar_irradiance(lat, lon, date, dt=1, Nt=24)
    print(df)
    print("\nDenní úhrn GHI (kWh/m^2):",
          (df['ghi'].sum() / 1000.0))  # Wh->kWh za 24 hodnot (přes hr)

    # Případně převod na numpy pole:
    ghi_array = df['ghi'].to_numpy()  # shape (24,)
    dni_array = df['dni'].to_numpy()
    dhi_array = df['dhi'].to_numpy()
    times_np = df.index.to_numpy()  # datetimes
