import { isPlacePhotosInput, isPlacePhotosResponse } from "../../../../../lib/places";
import { proxyPlaces } from "../../../../../lib/places-proxy";
export async function POST(request: Request) { return proxyPlaces(request, "/api/v1/places/photos", isPlacePhotosInput, isPlacePhotosResponse); }
