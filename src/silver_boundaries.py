"""Silver layer builder for Indian state and district administrative boundaries.

Reads geoBoundaries IND ADM1 (states) and ADM2 (districts) from Bronze,
filters to the three target states (Maharashtra, Tamil Nadu, Sikkim),
maps each district to its parent state via spatial containment/overlap,
and builds the 0.25-degree weather grid cell catalog with land-sea mask and
coastal / small-district assignment diagnostics.
"""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
from shapely.geometry import Point, box

from config.settings import (
    SILVER_DIR,
    SQLITE_DB_PATH,
    TARGET_STATES,
    WEATHER_GRID_STEP_DEG,
)
from src.bronze_ingest import load_manifest_rows


def _latest_asset(dataset: str, logical_key: str) -> dict[str, str]:
    matches = [
        r for r in load_manifest_rows()
        if r["dataset"] == dataset and r["logical_key"] == logical_key
    ]
    if not matches:
        raise RuntimeError(f"Missing Bronze asset: {dataset}/{logical_key}")
    return max(matches, key=lambda r: int(r["version"]))


def build_silver_boundaries(
    db_path: Path = SQLITE_DB_PATH,
) -> tuple[gpd.GeoDataFrame, gpd.GeoDataFrame, gpd.GeoDataFrame, pd.DataFrame]:
    """Build target state polygons, district polygons, and 0.25-deg weather grid mapping."""
    SILVER_DIR.mkdir(parents=True, exist_ok=True)
    base_dir = SILVER_DIR.parent.parent

    adm1_asset = _latest_asset("geoboundaries", "ind_adm1_geojson")
    adm2_asset = _latest_asset("geoboundaries", "ind_adm2_geojson")
    adm1_meta_asset = _latest_asset("geoboundaries", "ind_adm1_metadata")
    adm2_meta_asset = _latest_asset("geoboundaries", "ind_adm2_metadata")

    adm1_meta = json.loads((base_dir / adm1_meta_asset["file_path"]).read_text(encoding="utf-8"))
    adm2_meta = json.loads((base_dir / adm2_meta_asset["file_path"]).read_text(encoding="utf-8"))

    adm1_all = gpd.read_file(base_dir / adm1_asset["file_path"])
    adm2_all = gpd.read_file(base_dir / adm2_asset["file_path"])

    states_gdf = adm1_all[adm1_all["shapeName"].isin(TARGET_STATES)].copy()
    states_gdf = states_gdf.rename(columns={"shapeName": "state_name", "shapeID": "state_shape_id"})
    states_gdf = states_gdf[["state_shape_id", "state_name", "geometry"]].reset_index(drop=True)

    # Simplify slightly (~0.002 deg ~ 220m) ONLY for fast spatial overlay / grid area checks;
    # keep full/clean geometry in target_states/target_districts GeoJSONs
    states_proj = states_gdf.to_crs("EPSG:7755")
    states_gdf["area_sq_km"] = (states_proj.geometry.area / 1e6).round(2)
    states_gdf["boundary_source"] = adm1_meta.get("boundarySource", "")
    states_gdf["boundary_year"] = str(adm1_meta.get("boundaryYearRepresented", ""))
    states_gdf["boundary_updated_at"] = str(adm1_meta.get("sourceDataUpdateDate", ""))
    states_gdf["bronze_asset_id"] = adm1_asset["asset_id"]

    # Map ADM2 districts to the 3 target states by largest overlap area
    adm2_proj = adm2_all[["shapeID", "shapeName", "geometry"]].to_crs("EPSG:7755")
    candidates = gpd.sjoin(
        adm2_proj,
        states_proj[["state_shape_id", "state_name", "geometry"]],
        how="inner",
        predicate="intersects",
    )

    district_rows = []
    for shape_id, grp in candidates.groupby("shapeID"):
        d_geom_proj = grp.iloc[0].geometry
        d_area = d_geom_proj.area
        best_state = None
        best_overlap = 0.0
        for _, row in grp.iterrows():
            s_geom_proj = states_proj.loc[
                states_proj["state_name"] == row["state_name"], "geometry"
            ].iloc[0]
            overlap = d_geom_proj.intersection(s_geom_proj).area
            if overlap > best_overlap:
                best_overlap = overlap
                best_state = row["state_name"]
        if best_state and d_area > 0 and (best_overlap / d_area) > 0.50:
            d_wgs = adm2_all.loc[adm2_all["shapeID"] == shape_id].iloc[0]
            cent = d_wgs.geometry.representative_point()
            district_rows.append(
                {
                    "district_id": shape_id,
                    "district_name": d_wgs["shapeName"],
                    "state_name": best_state,
                    "rep_lat": round(cent.y, 5),
                    "rep_lon": round(cent.x, 5),
                    "area_sq_km": round(d_area / 1e6, 2),
                    "geometry": d_wgs.geometry,
                }
            )

    districts_gdf = gpd.GeoDataFrame(district_rows, crs="EPSG:4326").sort_values(
        ["state_name", "district_name"]
    ).reset_index(drop=True)
    districts_gdf["boundary_source"] = adm2_meta.get("boundarySource", "")
    districts_gdf["boundary_year"] = str(adm2_meta.get("boundaryYearRepresented", ""))
    districts_gdf["boundary_updated_at"] = str(adm2_meta.get("sourceDataUpdateDate", ""))
    districts_gdf["bronze_asset_id"] = adm2_asset["asset_id"]

    # Build 0.25-deg regular grid cells intersecting the 3 target states
    step = WEATHER_GRID_STEP_DEG
    cell_coords: set[tuple[float, float]] = set()
    states_simp = states_gdf.copy()
    states_simp["geometry"] = states_simp.geometry.simplify(0.005, preserve_topology=True)
    for _, srow in states_simp.iterrows():
        minx, miny, maxx, maxy = srow.geometry.bounds
        lons = np.arange(np.floor(minx / step) * step - step, np.ceil(maxx / step) * step + step + 1e-6, step)
        lats = np.arange(np.floor(miny / step) * step - step, np.ceil(maxy / step) * step + step + 1e-6, step)
        for lat in lats:
            for lon in lons:
                cell_box = box(lon - step / 2, lat - step / 2, lon + step / 2, lat + step / 2)
                if cell_box.intersects(srow.geometry):
                    cell_coords.add((round(float(lat), 4), round(float(lon), 4)))

    grid_records = [
        {
            "cell_id": f"{lat:.2f}_{lon:.2f}",
            "grid_lat": lat,
            "grid_lon": lon,
            "geometry": box(lon - step / 2, lat - step / 2, lon + step / 2, lat + step / 2),
        }
        for lat, lon in sorted(cell_coords)
    ]
    grid_gdf = gpd.GeoDataFrame(grid_records, crs="EPSG:4326")
    grid_proj = grid_gdf.to_crs("EPSG:7755")
    grid_proj["cell_area"] = grid_proj.geometry.area

    # Fast land-fraction check using simplified India ADM1 states intersecting the grid bbox
    adm1_nearby = adm1_all[adm1_all.geometry.intersects(grid_gdf.geometry.union_all().envelope)].copy()
    adm1_nearby["geometry"] = adm1_nearby.geometry.simplify(0.005, preserve_topology=True)
    adm1_nearby_proj = adm1_nearby[["shapeID", "geometry"]].to_crs("EPSG:7755")

    land_inter = gpd.overlay(
        grid_proj[["cell_id", "geometry"]],
        adm1_nearby_proj[["geometry"]],
        how="intersection",
        keep_geom_type=False,
    )
    land_inter["inter_area"] = land_inter.geometry.area
    land_by_cell = land_inter.groupby("cell_id")["inter_area"].sum().to_dict()

    grid_gdf["land_fraction"] = [
        round(min(1.0, max(0.0, land_by_cell.get(cid, 0.0) / area)), 4)
        for cid, area in zip(grid_gdf["cell_id"], grid_proj["cell_area"])
    ]
    grid_gdf["is_coastal_cell"] = ((grid_gdf["land_fraction"] > 0.01) & (grid_gdf["land_fraction"] < 0.99)).astype(int)
    grid_gdf["is_valid_land_cell"] = (grid_gdf["land_fraction"] >= 0.25).astype(int)

    # District <-> valid land cell overlay (area-weighted)
    dist_proj = districts_gdf[["district_id", "district_name", "state_name", "geometry"]].to_crs("EPSG:7755")
    dist_proj["geometry"] = dist_proj.geometry.simplify(500, preserve_topology=True)
    valid_grid_gdf = grid_gdf[grid_gdf["is_valid_land_cell"] == 1].copy()
    valid_grid_proj = grid_proj.loc[valid_grid_gdf.index, ["cell_id", "grid_lat", "grid_lon", "geometry"]].copy()

    # Count how many valid land cell centers fall strictly inside each district
    center_pts = gpd.GeoDataFrame(
        valid_grid_gdf[["cell_id"]],
        geometry=[Point(lon, lat) for lat, lon in zip(valid_grid_gdf["grid_lat"], valid_grid_gdf["grid_lon"])],
        crs="EPSG:4326",
    )
    center_join = gpd.sjoin(center_pts, districts_gdf[["district_id", "geometry"]], how="inner", predicate="within")
    centers_per_district = center_join.groupby("district_id")["cell_id"].count().to_dict()

    # Area-weighted intersection between districts and valid land grid boxes
    dist_cell_overlay = gpd.overlay(
        dist_proj,
        valid_grid_proj.merge(valid_grid_gdf[["cell_id", "is_coastal_cell"]], on="cell_id"),
        how="intersection",
        keep_geom_type=False,
    )
    dist_cell_overlay["inter_area"] = dist_cell_overlay.geometry.area

    mapping_rows = []
    diag_rows = []
    for _, drow in districts_gdf.iterrows():
        did = drow["district_id"]
        centers_in = int(centers_per_district.get(did, 0))
        sub = dist_cell_overlay[(dist_cell_overlay["district_id"] == did) & (dist_cell_overlay["inter_area"] > 0)]

        if not sub.empty:
            total_ov = sub["inter_area"].sum()
            coastal_cnt = int(sub["is_coastal_cell"].sum())
            method = "area_weighted_grid_cells" if centers_in > 0 else "polygon_cell_overlap_no_center"
            for _, r in sub.iterrows():
                mapping_rows.append(
                    {
                        "district_id": did,
                        "district_name": drow["district_name"],
                        "state_name": drow["state_name"],
                        "cell_id": r["cell_id"],
                        "grid_lat": r["grid_lat"],
                        "grid_lon": r["grid_lon"],
                        "weight": round(float(r["inter_area"] / total_ov), 6),
                        "assignment_method": method,
                    }
                )
            overlap_cnt = len(sub)
        else:
            rep_pt_proj = gpd.GeoSeries([Point(drow["rep_lon"], drow["rep_lat"])], crs="EPSG:4326").to_crs("EPSG:7755").iloc[0]
            dists = valid_grid_proj.geometry.centroid.distance(rep_pt_proj)
            nearest_idx = dists.idxmin()
            nearest_cell = valid_grid_gdf.loc[nearest_idx]
            method = "nearest_land_grid_cell_fallback"
            coastal_cnt = int(nearest_cell["is_coastal_cell"])
            overlap_cnt = 0
            mapping_rows.append(
                {
                    "district_id": did,
                    "district_name": drow["district_name"],
                    "state_name": drow["state_name"],
                    "cell_id": nearest_cell["cell_id"],
                    "grid_lat": nearest_cell["grid_lat"],
                    "grid_lon": nearest_cell["grid_lon"],
                    "weight": 1.0,
                    "assignment_method": method,
                }
            )

        diag_rows.append(
            {
                "district_id": did,
                "district_name": drow["district_name"],
                "state_name": drow["state_name"],
                "area_sq_km": drow["area_sq_km"],
                "grid_cell_centers_inside": centers_in,
                "overlapping_land_cells": overlap_cnt,
                "coastal_cells_used": coastal_cnt,
                "assignment_method": method,
            }
        )

    mapping_df = pd.DataFrame(mapping_rows)
    diag_df = pd.DataFrame(diag_rows)

    # Save simplified clean GeoJSONs for the 3 target states/districts (<2 MB total)
    states_out = states_gdf.copy()
    states_out["geometry"] = states_out.geometry.simplify(0.002, preserve_topology=True)
    districts_out = districts_gdf.copy()
    districts_out["geometry"] = districts_out.geometry.simplify(0.002, preserve_topology=True)
    states_out.to_file(SILVER_DIR / "target_states.geojson", driver="GeoJSON")
    districts_out.to_file(SILVER_DIR / "target_districts.geojson", driver="GeoJSON")

    states_meta_df = states_gdf.drop(columns=["geometry"])
    districts_meta_df = districts_gdf.drop(columns=["geometry"]).merge(
        diag_df.drop(columns=["district_name", "state_name", "area_sq_km"]),
        on="district_id",
        how="left",
    )
    grid_meta_df = grid_gdf.drop(columns=["geometry"])

    states_meta_df.to_csv(SILVER_DIR / "silver_states.csv", index=False)
    districts_meta_df.to_csv(SILVER_DIR / "silver_districts.csv", index=False)
    grid_meta_df.to_csv(SILVER_DIR / "silver_weather_grid_cells.csv", index=False)
    mapping_df.to_csv(SILVER_DIR / "silver_district_grid_map.csv", index=False)

    with sqlite3.connect(db_path) as conn:
        states_meta_df.to_sql("silver_states", conn, if_exists="replace", index=False)
        districts_meta_df.to_sql("silver_districts", conn, if_exists="replace", index=False)
        grid_meta_df.to_sql("silver_weather_grid_cells", conn, if_exists="replace", index=False)
        mapping_df.to_sql("silver_district_grid_map", conn, if_exists="replace", index=False)
        conn.commit()

    return states_gdf, districts_gdf, grid_gdf, mapping_df


if __name__ == "__main__":
    s_gdf, d_gdf, g_gdf, m_df = build_silver_boundaries()
    print("Target states:", s_gdf[["state_name", "area_sq_km"]].to_dict("records"))
    print("District counts by state:", d_gdf["state_name"].value_counts().to_dict())
    print("Total grid cells intersecting target bboxes:", len(g_gdf),
          "| valid land cells:", int(g_gdf["is_valid_land_cell"].sum()),
          "| coastal cells:", int(g_gdf["is_coastal_cell"].sum()))
    diag = pd.read_csv(SILVER_DIR / "silver_districts.csv")
    print("Assignment methods:", diag["assignment_method"].value_counts().to_dict())
    print("Districts with 0 cell centers inside:")
    print(diag[diag["grid_cell_centers_inside"] == 0][["state_name", "district_name", "area_sq_km", "overlapping_land_cells", "assignment_method"]].to_string(index=False))
